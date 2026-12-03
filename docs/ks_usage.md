# The KS grid: usage

The KS grid regressors (`LogLinearKS`, `LinearKS`) estimate the parameters by zooming a grid of synthetic samples weighted by the p-value of a two-sample KS test against the data, and invert that test's permutation p-value for a joint confidence set. This guide covers what is specific to them: the zoom-in and its early stop, the two backends and why the jax one is fast, the QMC noise option, `ks_test`, and what the KS statistic does and does not see. The shared machinery — the flows, the seeds, the confidence set by test inversion — is documented once in [usage.md](usage.md) and [test_inversion.md](test_inversion.md); the energy-distance alternatives to every statement below are in [energy_usage.md](energy_usage.md).

```python
import numpy as np
from raddest.api.fitter import LogLinearKS

regressor = LogLinearKS(xflow, yflow, seed=0, backend="jax")
params_mean, params_std, res_arr = regressor.fit(
    x_obs,
    y_obs,
    params_list=[np.linspace(1.5, 2.5, 7), np.linspace(0.2, 0.8, 7), np.linspace(0.05, 0.2, 5)],
    N=1000,
)
params_list = [
    np.linspace(params_mean[0] - 0.3, params_mean[0] + 0.3, 11),
    np.linspace(params_mean[1] - 0.15, params_mean[1] + 0.15, 11),
    np.linspace(params_mean[2] - 0.05, params_mean[2] + 0.05, 6),
]
cs = regressor.confidence_set(x_obs, y_obs, params_list, alpha=0.05, N=1000, permutations=200)
```

`res_arr` rows are `(k, b, sig, D, p)` — the grid point, its KS statistic, and its p-value; `params_mean` / `params_std` are the p-weighted mean and width of the final grid, and `params_std` is a width, not a confidence interval ([test_inversion.md](test_inversion.md) is where intervals come from).

## The weight: a ranking, not a test

The p-value that weights the grid is `ndtest`'s analytic approximation of the two-dimensional KS test — the Numerical Recipes formula, the statistic rescaled by the two samples' linear correlations and read off the one-dimensional Kolmogorov distribution. It is smooth, cheap, and monotone in the misfit, which is all a grid weight needs. It is not a calibrated test on a regression plane: at the true parameters of the log-linear mock its median is about 0.3 and it rejects a true null in about a third of datasets at level 0.2 (nominal only at 0.05). So `fit` ranks the grid with it and nothing else reads it: `confidence_set` inverts the permutation p-value of the same statistic instead, which is exact under the generator, and `ks_test` takes the analytic p only by default, for comparison.

## The zoom-in and its early stop

Each round the grid is regenerated around the p-weighted mean of the previous one, with a half-width of `max(d_par_min, n_sigma * std)` per axis (`gen_new_grid_kwargs`, default `n_sigma = 2`, `d_par_min = 0.2`; the sigma axis never goes below 0). The zoom stops early once the grid has settled: for `stop_patience` (default 2) consecutive rounds, the weighted center of every parameter moved by less than `stop_sigma` (default 2) times its standard error under the grid's weights — the weighted std over the square root of the effective number of grid points, `(sum w)^2 / sum w^2` — or by less than `atol + rtol * |center|` where that is larger. The rule is stated in standard errors because every round draws fresh synthetic noise and the center wanders at that scale once the grid has stopped moving: on the mock the center moves by 1–6% per round in the settled phase, so a plain relative tolerance of `1e-3` never fires, and a relative tolerance is meaningless for a parameter whose center sits near zero. `early_stop=False` runs all `max_i` rounds (the default 10; before the early stop existed, every fit did). On the example mock the zoom ends after 2–6 rounds, and the estimate differs from the full 10-round run by less than a third of the grid's width — the round-to-round noise. The final dense grid (`refine=True`, 20 points per axis around the final zoom grid) is unaffected.

## The two backends

`backend='numpy'` (default) evaluates the grid with one joblib worker per grid point (`num_process`, 10 by default); each point draws its synthetic sample through the numpy generator and runs the Fortran kernel of `ndtest` once per relabelling. `backend='jax'` evaluates the whole grid inside this process on the jax device: each point's sample is generated on the device from fixed reparameterized noise, and every relabelled split of its KS test is a matrix product of 0/1 indicator rows with the split labels. The statistic is the Fortran kernel's to the last digit (same Numerical-Recipes convention), the p-value the same, and the counts are exact — integers below `2^24` in float32. Both backends cover `fit` and `confidence_set`.

Measured at `N = 1000` against `M = 2000` with 200 permutations: a grid point costs about 0.12 s on one numpy worker (about 0.6 ms per relabelling) and about 2 ms warm on the jax backend after a compilation of 1–3 s per sample shape; a `21^3` confidence grid takes 1–3 min on 20 workers against about 15 s on jax, and the README-style `fit` about 30 s against 5 s.

On the numpy backend, joblib's threading backend is a little faster than the default loky processes on KS grids (and a little slower on energy grids), provided each thread gets the BLAS budget loky grants its workers — `MKL_NUM_THREADS = cpu_count // num_process`, set before numpy is imported; a thread otherwise sees the whole BLAS pool, and the oversubscription alone makes threading several times slower (limited timing tests on one 80-core host). The default stays loky. To try the threads:

```python
import os

os.environ["MKL_NUM_THREADS"] = str(os.cpu_count() // 10)  # before the first numpy import
import joblib

with joblib.parallel_backend("threading", n_jobs=10):
    params_mean, params_std, res_arr = regressor.fit(x_obs, y_obs, params_list=params_list)
```

### Why the jax backend is faster

The KS statistic is counting, and counting is cheap — the Fortran kernel takes 0.08 ms per call at that size. The numpy loop is slow for two reasons that have nothing to do with counting. First, it redoes the comparisons: the quadrant counts at a corner depend only on the pooled coordinates (`x_j <= x_i`, `y_j <= y_i`), and a relabelling changes only which points are called sample 1 — but the kernel's interface takes two samples, so every one of the 200 relabellings re-sorts, re-ranks, and re-compares everything; on top of that, the Python wrapper's sorting and gathering around each kernel call cost twice the kernel itself (56% of a relabelling against the kernel's 27%). Second, it runs on one CPU core. The jax route factors the computation the way the statistic is written: the 0/1 indicator matrices are built once per grid point (0.14 ms at that size), and the counts of all 201 splits — the observed one and the 200 relabellings — are one `(block, n) @ (n, 201)` product each, about 11 GFLOP of dense matrix products that a V100 runs at about 6 TFLOP/s, 7.9 µs per relabelling. That is the whole account: 200 times less comparison work, and the summation on a device with two orders of magnitude more arithmetic lanes per second than one core — 85 times faster per relabelling, about 80 times per grid point, measured. Twenty numpy workers recover a factor of about 25 by running the loop in parallel, which leaves the jax backend 4–5 times faster on a whole grid.

## QMC noise: `qmc=True`

Every grid point's synthetic sample carries two noise draws per point — the scatter and the observation noise. By default they are independent normals; with `qmc=True` each grid point draws them as a scrambled Sobol set of unit normals instead (its own scramble per grid point), on both backends and in `confidence_set`. The per-point statistic's simulation noise drops: at the truth on the mock, the std of the KS statistic across noise draws falls by about a quarter in variance at `N = 500` and by about a sixth at `N = 1000`. What it does not touch is the shared synthetic design — the flow draws of the x sample and the y error-matching table that every grid point reuses — which is Monte Carlo (pzflow exposes no latent-space sampling) and whose draw-to-draw offset is larger than the per-point noise. The regressor's `seed` fixes that design; averaging fits over seeds is the lever there. `qmc=True` needs a scatter function with an `eps` parameter (the library ones have it; a custom one without it is refused at construction).

## `ks_test`

`regressor.ks_test(params, x_obs, y_obs)` and `FlowVI.ks_test(x_obs, x_err)` compare a fresh synthetic sample with the data through the same statistic. By default the p-value is the analytic approximation — a ranking, see above. For a verdict pass `permutations=200`: the p-value is then the exact permutation p-value of the same statistic, `p = (1 + #(D_perm >= D)) / (1 + permutations)`, at the cost of one statistic evaluation per relabelling (about 0.6 ms at `N = 1000` against `M = 2000`). The single-pair test on the jax device is `raddest.reg.constructor.ks2d2s_permutation_jax(x1, y1, x2, y2, permutations=200, seed=0)`: a few milliseconds warm after a compilation of a few seconds per sample shape.

These two tests — `ks_test(permutations=200)` and `energy_test` — are the package's goodness-of-fit tests, at both levels: `FlowVI.ks_test` / `FlowVI.energy_test` test one fitted flow against its own data on its `(value, error)` plane, and the regressor's `ks_test` / `energy_test` test the full generator (both flows plus the parametric family) against the data at given parameters. There is no separate goodness-of-fit method: a flow pair that passes at the nominal rate is a good flow pair, and before reading a confidence set that excludes a plausible parameter, run the generator-level test at that parameter ([test_inversion.md](test_inversion.md), Section 3).

## What the KS statistic sees

The statistic is the supremum, over the data points as corners and the four quadrants, of the difference between the two empirical CDFs. Two consequences follow from that shape alone, at any sample size.

**It is exactly invariant to monotone transformations of each axis.** Only the ranks along each axis enter the quadrant counts, so multiplying an axis by 1000, taking its logarithm, or cubing it changes nothing — the statistic, the p-value, and the set are the same to the last digit (measured: the change is 0). A per-axis scale cannot sharpen the test; it is already scale-free.

**It is powerful against location shifts and weak against scatter changes.** A shift of the conditional mean by Δ moves the conditional CDF by up to `Δ / (σ sqrt(2 pi))` at some threshold, which grows without bound as Δ grows; a change of the scatter by a factor `1 + δ` moves the conditional CDF by at most about `0.24 δ` at any threshold, whatever σ — the CDF of a normal is scale-free, and a 20% wider scatter moves it by less than 0.05 everywhere. The supremum sees only that maximum shift, so the statistic responds to a 20% scatter change by a third of its value, where the energy distance — an integral of the CDF difference over the whole plane — responds fourfold; at the working size of the mock the rejection rate against `σ × 1.2` is 0.16 against the energy test's 0.29, and against `σ × 1.5` 0.76 against 1.00. This is why the KS confidence set is the wider one on the σ axis at every `N` ([test_inversion.md](test_inversion.md), Section 4). It is a property of the statistic, not of the sample or the implementation, and no setting changes it: for a narrow σ interval use the energy set ([energy_usage.md](energy_usage.md)) or the sandwich covariance of the gradient fit.

## The seed

The regressor's `seed` (constructor keyword, drawn fresh when omitted) is the one authority over its randomness: the synthetic-side inputs shared by all grid points, every grid point's own draws, and — on the jax backend — the noise blocks and the shared relabellings all derive from it, so two fits on one regressor are identical whatever numpy's global RNG holds, and `type(reg)(..., seed=reg.seed)` rebuilds a regressor's randomness. `fit` and `confidence_set` take no seed.
