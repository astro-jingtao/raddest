# The KS grid: usage

The KS search regressors (`LogLinearKS`, `LinearKS`) estimate the parameters by zooming a search of synthetic samples weighted by the p-value of a two-sample KS test against the data — a grid by default, a quasi-random point set on request — and invert that test's permutation p-value for a joint confidence set. This guide covers what is specific to them: the weight, the zoom-in, the two searches, the two backends, `ks_test`, and what the KS statistic does and does not see. The flows, the seeds and the confidence set are documented once in [usage.md](usage.md) and [test_inversion.md](test_inversion.md); the energy-distance counterpart of every statement here is in [energy_usage.md](energy_usage.md).

```python
from raddest.api.fitter import LogLinearKS

regressor = LogLinearKS(xflow, yflow, seed=0, backend="jax")
params_mean, params_std, res_arr = regressor.fit(
    x_obs,
    y_obs,
    box=[(1.5, 2.5), (0.2, 0.8), (0.05, 0.2)],
    n_grid_init=[7, 7, 5],
    N=1000,
)
cs_box = [
    (params_mean[0] - 0.3, params_mean[0] + 0.3),
    (params_mean[1] - 0.15, params_mean[1] + 0.15),
    (params_mean[2] - 0.05, params_mean[2] + 0.05),
]
cs = regressor.confidence_set(
    x_obs, y_obs, cs_box, n_grid=[11, 11, 6], alpha=0.05, N=1000, permutations=200
)
```

`res_arr` rows are `(k, b, sig, D, p)` — the parameter point, its KS statistic and its p-value; `params_mean` / `params_std` are the p-weighted mean and width of the final round's points, and `params_std` is a width, not a confidence interval ([test_inversion.md](test_inversion.md) is where intervals come from).

## The weight: a ranking, not a test

The p-value that weights the grid is `ndtest`'s analytic approximation of the two-dimensional KS test. It is smooth, cheap and monotone in the misfit, which is all a grid weight needs. It is not calibrated on a regression plane: at the true parameters of the log-linear mock its median is about 0.3, and it rejects a true null in about a third of datasets at level 0.2 (nominal only at 0.05). So `fit` ranks the grid with it and nothing else reads it: `confidence_set` inverts the permutation p-value of the same statistic instead, which is exact under the generator.

## The zoom-in and its early stop

Each round the searched region is regenerated around the p-weighted mean of the previous one, as a box whose half-width per axis is `max(n_sigma * std, n_cell * cell + d_par_min)`: the p-weighted std of the round, or a floor of `n_cell` cells of the current grid plus `d_par_min` (`gen_new_box_kwargs`; defaults `n_sigma = 2`, `n_cell = 1`, `d_par_min = 1e-3`; a cell is the grid's spacing along the axis — the box's width over `n_points` for a point set; the sigma axis never goes below 0). The floor keeps a zoom going when the weights collapse onto one point (the next box still spans a cell around it, and the optimum is at most one cell away) and shrinks with the zoom, so `d_par_min` is free to take the parameter's own units, or 0. The grid is laid on the box with `n_grid` values per axis (default 10; `2 * n_grid` in the refinement, `n_grid_refine`). The zoom stops early once the search has settled: for `stop_patience` (default 2) consecutive rounds, the weighted center of every parameter moved by less than `stop_sigma` (default 2) times its standard error under the grid's weights — the weighted std over the square root of the effective number of grid points, `(sum w)^2 / sum w^2` — or by less than `atol + rtol * |center|` where that is larger. The rule is stated in standard errors because every round draws fresh synthetic noise and the center wanders at that scale once the grid has stopped moving (1–6% per round on the mock), so a plain relative tolerance never fires. `early_stop=False` runs all `max_i` rounds (the default 10). On the example mock the zoom ends after 2–6 rounds, and the estimate differs from the full 10-round run by less than a third of the grid's width. The final dense grid (`refine=True`, 20 points per axis around the final zoom grid) is unaffected.

## Two searches: a grid or a point set

`box` is always one `(low, high)` pair per parameter, whatever `method` is chosen. `method` names what every round evaluates, and nothing else decides it. `method='grid'` (the default) lays a cartesian grid on each round's box (`n_grid` in zoom rounds, default 10; `n_grid_init` in round 0, defaulting to `n_grid`; `n_grid_refine` in refinement, defaulting to `2 * n_grid`): the `n_grid_init=[7, 7, 5]` above is a 7 × 7 × 5 grid, 245 points. `method='qmc'` evaluates scrambled Sobol points of each round's box (`n_points` in zoom rounds, defaulting to the power of two closest to `10 ** n_par`; `n_points_init` in round 0, defaulting to `n_points`; `n_points_refine` in refinement, defaulting to `2 ** n_par * n_points`, which equals the power of two closest to `20 ** n_par` at default `n_points`, matching the grid's evaluation budget):

```python
params_mean, params_std, res_arr = regressor.fit(
    x_obs,
    y_obs,
    box=[(1.5, 2.5), (0.2, 0.8), (0.05, 0.2)],
    method="qmc",
    n_points=256,
    n_points_refine=512,
)
```

Each QMC count that is not a power of two is rounded up to one, with a printed notice. Passing grid counts with `method='qmc'` or point counts with `method='grid'` is checked by `check` (`'raise'` by default, `'warn'`, or `'skip'`). At a power of two each parameter takes `n_points` distinct, evenly spread values and the points cover the joint box uniformly. So one round costs 256 evaluations and resolves each of the three parameters as finely as a 256-value axis would, where a grid with 256 values on every axis would cost `256 ** 3`, about 16.8 million evaluations: the point set gives up the cartesian product (it never evaluates every combination) for a fine scan of each parameter at a cost that does not grow with the number of parameters. Use the grid up to about four parameters and the point set beyond, or wherever a grid of the wanted density does not fit the budget. `confidence_set` takes the same `box`, `method`, `n_grid`, `n_points`, and `check` ([test_inversion.md](test_inversion.md)).

## The two backends

`backend='numpy'` (default) evaluates the grid with one joblib worker per grid point (`num_process`, 10 by default); each point draws its synthetic sample through the numpy generator and runs the Fortran kernel of `ndtest` once per relabelling. `backend='jax'` evaluates the whole grid inside this process on the jax device: the 0/1 indicator matrices of a grid point are built once, and the counts of all its relabelled splits are matrix products. The statistic is the Fortran kernel's to the last digit (same Numerical-Recipes convention), the p-value the same, and the counts are exact — integers below `2^24` in float32, the 0/1 products computed at full precision, so also on a device whose float32 default is reduced (TF32 on Ampere and later). Both backends cover `fit` and `confidence_set`.

Measured at `N = 1000` against `M = 2000` with 200 permutations: a grid point costs about 0.12 s on one numpy worker and about 2 ms warm on the jax backend, after a compilation of 1–3 s per sample shape; a `21^3` confidence grid takes 1–3 min on 20 workers against about 15 s on jax, and the README-style `fit` about 30 s against 5 s. The gap is structural: the comparisons the statistic counts depend only on the pooled coordinates, so the jax route computes them once per grid point and leaves the summation to the device, where the numpy route re-sorts and re-compares everything for every relabelling on one core.

On the numpy backend, joblib's threading backend is a little faster than the default loky processes on KS grids (and a little slower on energy grids), provided each thread gets the BLAS budget loky grants its workers — `MKL_NUM_THREADS = cpu_count // num_process`, set before numpy is imported; a thread that sees the whole BLAS pool makes threading several times slower. The default stays loky. To try the threads:

```python
import os

os.environ["MKL_NUM_THREADS"] = str(os.cpu_count() // 10)  # before the first numpy import
import joblib

with joblib.parallel_backend("threading", n_jobs=10):
    params_mean, params_std, res_arr = regressor.fit(x_obs, y_obs, box=box, n_grid_init=[7, 7, 5])
```

## `ks_test`

`regressor.ks_test(params, x_obs, y_obs)` and `FlowVI.ks_test(x_obs, x_err)` compare a fresh synthetic sample with the data through the same statistic. By default the p-value is the analytic approximation — a ranking, see above. For a verdict pass `permutations=200`: the p-value is then the exact permutation p-value of the same statistic, `p = (1 + #(D_perm >= D)) / (1 + permutations)`, at the cost of one statistic evaluation per relabelling. The single-pair permutation test on the jax device is `raddest.reg.constructor.ks2d2s_permutation_jax(x1, y1, x2, y2, permutations=200, seed=0)`.

`ks_test(permutations=200)` and `energy_test` are the package's goodness-of-fit tests, at both levels: `FlowVI.ks_test` / `FlowVI.energy_test` test a fitted flow against its own data, and the regressor's `ks_test` / `energy_test` test the full generator (both flows plus the parametric family) at given parameters. There is no separate goodness-of-fit method: before reading a confidence set that excludes a plausible parameter, run the generator-level test at that parameter ([test_inversion.md](test_inversion.md)).

## What the KS statistic sees

The statistic is the supremum, over the data points as corners and the four quadrants, of the difference between the two empirical CDFs. Two consequences follow from that shape alone, at any sample size.

**It is exactly invariant to monotone transformations of each axis.** Only the ranks along each axis enter the counts, so a per-axis scale cannot sharpen the test; it is already scale-free.

**It is powerful against location shifts and weak against scatter changes.** The supremum sees only the largest shift of the conditional CDF, and the CDF of a normal is scale-free: a 20% wider scatter moves it by less than 0.05 everywhere. At the working size of the mock the rejection rate against `σ × 1.2` is 0.16 against the energy test's 0.29, and against `σ × 1.5` 0.76 against 1.00. This is why the KS confidence set is the wider one on the σ axis at every `N` ([test_inversion.md](test_inversion.md)). It is a property of the statistic, and no setting changes it: for a narrow σ interval use the energy set ([energy_usage.md](energy_usage.md)) or the sandwich covariance of the gradient fit.
