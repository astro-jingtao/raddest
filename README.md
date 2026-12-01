# raddest 

The JAX-based Python implementation of the raddest (Regression for Astronomical Data with realistic Distributions, Errors and non-lineariTy) algorithm.

## Installation

It is recommended to use a Python virtual environment to install and run `raddest`. First, create a virtual environment:

```bash
conda create -n raddest python=3.9 matplotlib ipykernel
conda activate raddest
```

The `python==3.9` is the development version of `raddest`, and the `python>3.9` should also work. If you find any issues with higher versions, please let me know by raising an issue.

The `python<3.9` is not supported due to the requirement of `optax`.

`matplotlib` and `ipykernel` are used for running the jupyter notebook example.

Install the `JAX` package following the instructions on the [official website](https://jax.readthedocs.io/en/latest/installation.html). Choose CPU or GPU version based on your hardware, the GPU version is recommended (if your machine supports it) for faster computation.

Then, install `raddest` using pip:

```bash
pip install git+https://github.com/astro-jingtao/raddest.git
```

Another package `ndtest` is required for using the `raddest` package. Install it following the instructions in [astro-jingtao/ndtest](https://github.com/astro-jingtao/ndtest?tab=readme-ov-file#installation) (or [its gitee mirror](https://gitee.com/the-wind-is-still-like-snow/ndtest#installation) for the user have trouble with using github).


Now. `raddest` should be ready to use.

## Usage

See the notebook in the `examples` folder for an example usage of `raddest`. The regressor classes and how the fit-strategy and model-family axes compose are diagrammed in [`docs/regressors.md`](docs/regressors.md).

You need `corner` to run these examples. If you don't have, install it by
```bash
pip install corner
```

### Fitting with the energy distance

Besides the likelihood-based (`LogLinearML` and friends) and KS-grid-based (`LogLinearKS` and friends) methods, the two-sample energy distance can be used as the distribution-distance criterion, with two optimizers.

Grid search weighted by energy-test p-values (each grid point generates a synthetic sample and compares it to the observed one with a permutation test on the energy distance):

```python
from raddest.api.fitter import LogLinearEnergyPT

regressor = LogLinearEnergyPT(xflow, yflow, permutations=200)
params_mean, params_std, res_arr = regressor.fit(x_obs, y_obs, params_list=params_list, N=1000)
```

The p-value of a grid point is a permutation p-value and cannot fall below `1 / (permutations + 1)` — 0.005 at the default 200. Every grid point whose synthetic sample is clearly distinguishable from the data sits at that floor, so the weights carry information only in the window around the optimum where they stay above it; outside the window they are a constant, and once the test's power exceeds the grid spacing the p-weighted mean degenerates to the grid's arithmetic center. Raising `permutations` widens the window (10000 resolves p-values down to 1e-4) but cannot reach the far tail: below the floor the energy statistic itself keeps growing with the misfit — which is what the gradient fitter below uses — while the p-value is saturated. Unlike the KS statistic, the energy statistic has no distribution-free null (its shape depends on the pooled sample), so there is no analytic approximation to fall back on below the floor.

Two options tame the `O((N + M)^2 * permutations)` cost of each grid point: `chunk_size`/`chunk_iter` estimate every distance on random sub-samples (`pted` 1.4.1's chunked mode), and `backend='jax'` evaluates the whole grid in a single jax process with the permutation tests as batched matrix products — orders of magnitude faster on a GPU, and it needs no worker processes:

```python
regressor = LogLinearEnergyPT(xflow, yflow, permutations=200, backend="jax")
```

The numpy backend runs one grid point per joblib worker (`num_process`, 10 by default) on joblib's default process backend, loky. Limited timing tests — one 80-core host, 75-point grids with 10 workers, eight alternating rounds in fresh processes — found joblib's threading backend faster on the KS grids and slower on the energy grids, provided each thread gets the BLAS budget loky grants its workers (`MKL_NUM_THREADS = cpu_count // num_process`, set before numpy is imported; a thread otherwise sees the whole BLAS pool, and the oversubscription alone makes threading 2–3× slower). With that budget a KS grid took 0.13 s against 0.16–0.20 s on loky at `N = 400` against `M = 2000` and 0.17 s against 0.23 s at `N = 1000` against `M = 10000` (minima over the rounds; medians 0.16 against 0.23 and 0.23 against 0.39), and the first grid of a process skips the 1.3 s of worker start-up that loky pays; an energy grid took 7–30% longer per warm grid (permutation weights and the closed-form law alike). The default stays loky. To try the threads on a KS fit, set the variable in the first cell and wrap the fit:

```python
import os
os.environ["MKL_NUM_THREADS"] = str(os.cpu_count() // 10)  # before the first numpy import
import joblib

with joblib.parallel_backend("threading", n_jobs=10):
    params_mean, params_std, res_arr = regressor.fit(x_obs, y_obs, params_list=params_list)
```

The regressor's `seed` (constructor keyword of every regressor, `RegressorBase`) is the one authority over its randomness: the synthetic-side inputs shared by all grid points (the x draw and the y error-matching table), every grid point's own scatter, observation noise and permutations (numpy backend), and the jax backend's noise and shared permutation masks all derive from it, so two fits on one regressor are identical to the last bit whatever numpy's global RNG holds. Constructed without a seed, a regressor draws one at construction and records it as `seed`, so the same regressor still repeats itself and `type(reg)(..., seed=reg.seed)` rebuilds it; two regressors built without a seed differ, the way two draws from `numpy.random` differ. `fit` takes no seed.

See `example/fit_loglinear_energy.ipynb` for a run of both optimizers and both grid backends.

Gradient descent on the energy distance itself (the synthetic sample is generated differentiably from the parameters, and the energy distance to the observed sample is minimized with adam):

```python
from raddest.api.fitter import LogLinearEnergyGrad
import jax.numpy as jnp

regressor = LogLinearEnergyGrad(xflow, yflow, seed=0)
params_hat, loss_history = regressor.fit(x_obs, y_obs, jnp.asarray([k0, b0, sig0]), N=1000)
```

The regressor's `seed` is the one authority over its randomness: `fit` draws its whole synthetic sample from it, `covariance` evaluates the sandwich on that same design, and `bootstrap` derives every replicate's draws from a child of it. The estimator's variance has a data part (scaling as `1 / M`) and a simulation part (scaling as `1 / (n_seeds * N)`); a single design's minimizer sits about 0.7 standard errors from the value the estimator averages over designs, so report a point estimate with its interval (`covariance`, `bootstrap`) or pass several `n_seeds` (independent synthetic samples whose losses are averaged; the cost per step grows linearly) or a large `N`. A pairs bootstrap averages the designs for free: every replicate draws a fresh one, so the mean of its replicates is the design-averaged estimate, with the sandwich's data part and the replicate std over `sqrt(B)` as its standard error in quadrature; the parametric replicates stay centred on the single-design estimate and do not average it away. The sandwich is always the one on the fitting design. `scale` (one positive multiplier per feature, `(x, y)`) weights the features of the distance the fit minimizes — a misfit of `y` weighs more against a misfit of `x` with a larger `y` multiplier, and a common factor changes nothing but the loss's units. The scale is part of the data, not of the regressor: `covariance` and `bootstrap` take it explicitly and default to no scaling, since a different scale defines a different estimator. `fit` records what it did as `fit_record_` — a digest of the data, the estimate, the design (`N`, `n_seeds`, `scale`, the ranges) and the optimizer settings — and `covariance(x_obs, y_obs, last_fit=True)` / `bootstrap(x_obs, y_obs, last_fit=True)` take all of that from the fit, so the sandwich or the refits are the fitted estimator's without passing anything back; called with explicit arguments instead, the two methods check them against the record (`check='warn'` lists every difference in a `UserWarning` — another `N`, another scale, other data, a point other than the estimate — `check='raise'` raises, `check='skip'` compares nothing). The stateless tools (`sample`, `ks_test`, `energy_test`) and the ML integration design default their per-call `seed` to the regressor's seed too, so a call on one regressor repeats itself; pass another `seed` for another draw. `FlowVI.fit`, `FlowVI.sample`, and the flow sampling take `seed` per call, None meaning fresh.

Three methods give the uncertainty of a gradient fit, answering three different questions. `regressor.covariance(x_obs, y_obs, params_hat)` returns the two-sample sandwich covariance of the estimate — the usual covariance matrix, with its data part and simulation part returned separately — for the cost of one loss evaluation (tens of milliseconds); it is evaluated in float32, whose squared distances are exact to rounding, so it agrees with a float64 evaluation of the same design to about $10^{-5}$, standard errors included. `regressor.bootstrap(x_obs, y_obs, params_hat, B=100, method='pairs')` refits `B` times on resampled data with a fresh synthetic side per replicate (`'pairs'` resamples the observed pairs, `'parametric'` draws new data from the fitted model) and returns the replicates and the normal interval around the estimate; the fresh synthetic side is what makes the interval one for the truth rather than for one synthetic sample's minimizer, and it costs `B` fits. `LogLinearEnergyPT(xflow, yflow).confidence_set(x_obs, y_obs, params_list, alpha=0.05)` inverts the energy permutation test on a grid around the estimate: the exact joint confidence set `{theta : p(theta) > alpha}` under the model, returned with its axis projections (marginal intervals, wider than an interval for one parameter alone) and the axes on which it runs to the grid boundary; a slice through the estimate is a conditional set, not an interval. The theory behind the three is derived in [docs/theory.md](docs/theory.md).

Both regressors also provide `energy_test(params, x_obs, y_obs)`, which evaluates the fitted model against the observed data with a fresh synthetic sample. It returns the energy distance, its two-tailed permutation p-value, and an overfit flag: True when the synthetic sample is closer to the data than random splits of the two are, which parameters fitted to this same data with the energy distance itself produce. The flag needs `permutations >= 1 / alpha - 1` (19 at the default `alpha` = 0.05) to be able to fire; fewer permutations draw a warning. `raddest.reg.energy.permutation_resolution` answers the underlying questions for either mode: the smallest p-value a permutation count can return (`1 / (1 + permutations)`, the smallest level at which the test can reject) and the spacing of the attainable p-values, or the smallest count reaching a given level. `two_tailed=False` returns the one-tailed p-value (small only when the samples differ) without the flag. The same test is available for a fitted flow as `FlowVI.energy_test(x_obs, x_err)`. Each evaluation costs `O((N + M)^2 * permutations)`; reduce `N` or `permutations` for large datasets. The energy distance weights the features by their spread, so an axis spanning a wider range dominates the test — on `FlowVI`'s `(x_obs, x_err)` plane the raw units test `x_obs` almost alone; `scale` rebalances them: one positive multiplier per feature, or the preset `"unit_variance"` (`1 / std` of every feature of the pooled sample, computed by the test, so each feature enters with unit variance). A common factor changes nothing, and a scale computed from the pooled samples keeps the test exact. `LogLinearEnergyPT` and the other energy grid regressors take the same `scale` at construction (both backends), where it is the weighting of every grid point's test.

`raddest.reg.energy.energy_null(x, y, law=...)` gives the permutation null of one pair of samples in closed form: the statistic, the exact mean and standard deviation of its permutation distribution (identities of the permutation distribution, available from the distance matrix alone), the standardized statistic `z`, and the p-value of a law for the null's shape — with no permutation floor. The null's shape is the Gaussian quadratic form over the spectrum of the double-centred distance matrix, and three laws approximate it: `law='rank_one'` (a scaled `chi2_1`, `chi2.sf(1 + sqrt(2) z, 1)`; exact when the pooled sample is a ridge — the regression plane is one, one eigenvalue carries about 90% of the spectrum — and conservative by factors of 1.3–100 otherwise, never anti-conservative; the cheapest, no matrix product), `law='three_moment'` (the default; a scaled `chi2_d` with `d = 8 / skew^2` matching the null's skewness, which needs one matrix product; calibrated within 5% down to p = 1e-2 and 18% down to 1e-3 on every sample family measured, ridges and isotropic alike, anti-conservative by up to 42% at 1e-4), and `law='quadratic'` (the exact distribution of the quadratic form by Imhof's inversion over all eigenvalues; calibrated within 15% down to 1e-4; needs an eigendecomposition — 10 s against 3 s for the three-moment law at 10000 pooled points on the host, 4 s against 0.2 s on the device). [docs/theory.md](docs/theory.md) §5 tabulates the three against the permutation test: cost, measured time at three sample sizes, and the direction and size of each one's deviation.

The energy grid regressors weight the grid by a closed-form law: `weight='three_moment'` by default, `weight='permutation'` for the permutation p-value. Beyond the permutation floor — where every permutation p-value is the same `1 / (permutations + 1)` and the weights carry no information, which at 10000 observed points is every grid point of the zoom-in — the law keeps ranking the grid, and within the floor it ranks it as the permutation p-value does (measured on a regression plane: Spearman 1.00 within the resolvable window for the rank-one law, 2000 permutations). The laws guide a grid and are not a test — `confidence_set` refuses them. The derivation is in [docs/theory.md](docs/theory.md) §5. On the jax backend, `LogLinearEnergyPT(..., batch_size=B)` walks each grid point's pooled distance matrix in row slabs of `B` points instead of holding it whole (two `4 n²`-byte float32 arrays plus workspace: 2 GB at n = 10400 under `'three_moment'`, 15 GB at n = 30400), with the same p-values to float32 roundoff — for devices whose memory the whole matrices would exceed; the default `None` holds the whole matrix, and `weight='quadratic'` cannot be batched (its eigendecomposition needs the whole matrix).

## Development

- Tests: `pytest -q` from the repo root; select the GPU with `--cuda-device=<id>` (default `0`) when device 0 is busy.
- Notebooks: `*.ipynb` are normalized on `git add` by [nbstripout](https://github.com/kynan/nbstripout) — code and outputs are kept, metadata and execution counts are stripped. One-time setup after cloning:

```bash
pip install nbstripout
nbstripout --install
git config filter.nbstripout.clean "$(python -c 'import sys; print(sys.executable)') -m nbstripout --keep-output"
```

## Claude skill

The package ships a Claude Agent Skill (`raddest-regression`) that guides an agent through choosing and running the fitting methods. After installing `raddest`, print the installed skills root and the deployment guide with:

```bash
python -m raddest.skills
```

See the printed `SKILL-DEPLOY.md` for how to link the skill into Claude Code.

## Citation

If you use `raddest` in your research, please cite the following paper:

```
@ARTICLE{2024arXiv241108747J,
       author = {{Jing}, Tao and {Li}, Cheng},
        title = "{Regression for Astronomical Data with Realistic Distributions, Errors and Non-linearity}",
      journal = {arXiv e-prints},
     keywords = {Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Astrophysics of Galaxies},
         year = 2024,
        month = nov,
          eid = {arXiv:2411.08747},
        pages = {arXiv:2411.08747},
          doi = {10.48550/arXiv.2411.08747},
archivePrefix = {arXiv},
       eprint = {2411.08747},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2024arXiv241108747J},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

## Acknowledge

The implementation of multivariate Gauss Hermite quadrature is taken from https://github.com/arjungecon/QmUaArNkTet/blob/main/Final%20Assignment/PyCode/Code/ExpectationMultivariateNormal.py.

The energy-distance fitting methods (`raddest.reg.energy` and the `*Energy*` regressors) use the two-sample energy test as implemented in [pted](https://github.com/ConnorStoneAstro/pted) 1.4.1 (`pted.pted`, including its chunked mode `pted_chunk_numpy`) as their reference implementation.

Tao Jing thanks Ce Sui, Kai Wang, Kangning Diao, Yangyao Chen, and Zechang Sun for various fruitful discussions about this project.

Tao Jing thanks Ce Sui, Junkai Zhang, and Qinglin Ma for early test of this package.
