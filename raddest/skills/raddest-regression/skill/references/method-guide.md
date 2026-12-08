# Method Guide — worked recipes per fitting family

Read when writing actual fitting code. Each section is a complete, minimal call sequence; the classes come from `raddest.api.fitter` and `raddest.api.flowvi`, the transfer from `raddest.transfer`.

## 1. Flow fitting preamble (every family)

```python
import numpy as np
from raddest.api.flowvi import FlowVI
from raddest.transfer import NegLogPlus


def fit_flow(v_obs, v_err):
    flow = FlowVI(
        x_min=float(v_obs.min()) * 0.5,
        x_max=float(v_obs.max()) * 1.1,
        x_err_min=0,
        x_err_max=float(v_err.max()) * 1.2,
        transfer=NegLogPlus(),
        transfer_params=[float(np.median(v_obs)), float(np.median(v_err))],
    )
    flow.fit(
        v_obs,
        v_err,
        n_pre=100,
        n_train=1000,
        n_node=21,
        x_min=float(v_obs.min()) * 0.5,
        x_max=float(v_obs.max()) * 1.1,
        x_err_min=0,
        x_err_max=float(v_err.max()) * 1.2,
        seed=0,  # any fixed seed: the pre-training batches and the built flow's initialization are random
    )
    return flow


xflow = fit_flow(x_obs, x_err)
yflow = fit_flow(y_obs, y_err)
```

`NegLogPlus` maps a strictly positive variable to an unbounded one; use it whenever the quantity is positive (fluxes, masses, radii). Omit `transfer` for variables that can be negative. `fit` prechecks the data by default (`precheck=True`, `precheck_action='warn'`): a `variance_too_small` warning means that within some x_err bins the scatter of the values is smaller than the errors alone produce — `Var(x_obs | x_err) >= E[x_err^2]` is impossible to violate with correct errors — so the errors are overestimated or mislabeled there and no flow passes its check; fix the data rather than the training; `raddest.plotting.plot_variance_check(v_obs, v_err)` draws the condition — the scatter of the values against the size of the errors, with the bins. The other codes (`non_finite`, `non_positive_error`, `too_few_points`, `degenerate_error`, `out_of_range`, `duplicates`) name structural problems. Train until the flow is neither underfitted nor overfitted: `flow.ks_test(v_obs, v_err, permutations=200)` does not reject, and `flow.energy_test(v_obs, v_err, scale="unit_variance")` does not reject in either direction — a small p-value with `overfit=False` is underfitting, cured by raising `n_train`; with `overfit=True` it is overfitting, a capacity the sample size does not support.

## 2. ML likelihood family

```python
from raddest.api.fitter import LogLinearML

regressor = LogLinearML(xflow, yflow, seed=0)
params_ml, params_std, cov = regressor.fit(
    x_obs,
    x_err,
    y_obs,
    y_err,
    params_0=np.array([1.5, 0.0, 0.2]),  # (k, b, sig)
)
```

`fit` runs gradient ascent on the exact likelihood (Gauss-Hermite integration over the error convolution) and returns the ML parameters, their std from the inverse Hessian, and the covariance (evaluated on the integration design the optimizer ran on). Start `sig` (last element) positive; bad starts mostly manifest as slow convergence — check `verbose=True` output. The integration weights rest on a 20000-point KDE sample of p(y); the regressor's `seed` (constructor, as above) fixes that design, and every method of the regressor — `fit`, `log_likelihood`, `log_posterior`, `get_cov`, `get_posterior_qmc`, `get_posterior_mcmc` — builds the same design from it by default, so numbers computed on one regressor are comparable without passing seeds around (`get_cov` after `fit` lands on the fit's design). A per-call `seed=` on any of them overrides the design for that call.

Piecewise variant: `PiecewiseLogLinearML(xflow, yflow, n_piece)` with parameter layout `(b0, x0, k_1..k_n, dx_1..dx_{n-1}, sig)` — intercept and first breakpoint, per-piece slopes, breakpoint spacings (positive), and scatter; its student-t twin `PiecewiseLogLinearStudentTML(xflow, yflow, n_piece)` appends the degrees of freedom before the scatter, `(b0, x0, k_1..k_n, dx_1..dx_{n-1}, df, sig)`.

## 3. KS search family

```python
from raddest.api.fitter import LogLinearKS

regressor = LogLinearKS(xflow, yflow, seed=0)
params_mean, params_std, res_arr = regressor.fit(
    x_obs,
    y_obs,
    box=[(1.0, 3.0), (-0.5, 1.5), (0.05, 0.2)],  # (k, b, sig)
    n_grid_init=[10, 10, 5],
    N=1000,
    num_process=10,
)
```

`res_arr` rows are `(k, b, sig, D, p)` — parameter values plus the KS statistic and p-value of that point. The zoom-in loop re-centers the search on the p-weighted parameter mean and stops early once that center has settled (moved by less than 2 standard errors for 2 rounds: `early_stop`, `stop_sigma`, `stop_patience`; `early_stop=False` runs all `max_i` rounds); the returned `params_mean` / `params_std` summarize the final round; `params_std` is a p-weighted width, not a confidence interval. Set `refine=False` to skip the final dense pass. The KS statistic is exactly invariant to monotone per-axis rescaling and is weak against scatter changes (a 20% wider scatter moves the conditional CDF by less than 0.05 everywhere): for a narrow σ interval use the energy set or the gradient fit's sandwich. `docs/ks_usage.md` has the whole KS guide. `box` is always one `(low, high)` pair per parameter; `method` names what each round evaluates: `'grid'` (the default) uses `n_grid_init` / `n_grid` (default 10) / `n_grid_refine` (default `2 * n_grid`), and `'qmc'` uses `n_points_init` / `n_points` (default nearest power of two to `10 ** n_par`) / `n_points_refine` (default `2 ** n_par * n_points`, nearest power of two to `20 ** n_par` at default `n_points`; explicit counts rounded up to a power of two), the route for a model with many parameters; cross-method counts are checked under `check` (`'raise'`, `'warn'`, or `'skip'`).

The p-value in `res_arr` is `ndtest`'s analytic approximation of the KS test, which ranks the grid but is not a calibrated test on a regression plane: at the true parameters of the log-linear mock its median is 0.27 to 0.36 and it rejects a true null in 24 to 35% of datasets at level 0.2 (300 null datasets per configuration). The confidence set therefore comes from `regressor.confidence_set(x_obs, y_obs, box, n_grid=[11, 11, 6], alpha=0.05, permutations=200)` — the same joint set `{theta : p(theta) > alpha}` with its axis projections as the energy family's `confidence_set` (section 4), exact under the model because it inverts the permutation p-value of the KS statistic: each parameter point relabels the pooled sample `permutations` times. Construct the regressor with `backend="jax"` to evaluate the whole point set on the jax device — a few milliseconds per point at `N = 1000` against `M = 2000` with the default 200 permutations, for `fit` and `confidence_set` alike; on the numpy backend a point costs about 0.2 s divided by `num_process`. Take the axis projections as marginal intervals, widen the box where `censored` is set, and do not read a slice through the estimate as an interval. What the sets of the two search families mean, cost and see is documented in `docs/test_inversion.md`.

## 4. Energy search family

```python
from raddest.api.fitter import LogLinearEnergyPT

regressor = LogLinearEnergyPT(xflow, yflow, permutations=200, seed=0)
params_mean, params_std, res_arr = regressor.fit(
    x_obs,
    y_obs,
    box=[(1.0, 3.0), (-0.5, 1.5), (0.05, 0.2)],
    n_grid_init=[10, 10, 5],
    N=1000,
    num_process=10,
)
```

Same search machinery as the KS family, `method='qmc'` included; each point's weight is the one-tailed permutation p-value of the two-sample energy distance between generated and observed 2D points. `res_arr` rows are `(k, b, sig, E, p)`.

The default weight is the three-moment law of the closed-form null: each grid point's statistic is standardized by the exact mean and sd of its own permutation null and turned into a p-value through a scaled `chi2_d` of the null's skewness (`raddest.reg.energy.energy_null`), so there is no permutation floor. `weight='permutation'` gives the exact permutation p-value instead — floored at `1 / (permutations + 1)`, so every grid point far from the optimum shares the same p and carries no information as a weight; with many data the whole zoom-in grid sits at that floor and the p-weighted mean degenerates to the grid's centre, which is why the law is the default. `weight='quadratic'` is the exact distribution of the null (calibrated to 1e-4, at the price of an eigendecomposition per grid point; beyond its work cap — p below about 2e-18 at 10^4 pooled points — a grid point silently takes the three-moment law's value, with no per-point flag) and `weight='rank_one'` the cheapest law (exact for a ridge-like pooled sample, conservative otherwise); the comparison table is `docs/energy_theory.md` §5. `params_std` is a p-weighted width, not a confidence interval. The laws guide a grid and are not a test — `confidence_set` refuses them (construct with `weight='permutation'` for a confidence set).

On the jax backend, a device too small for the whole pooled distance matrix (2 GB at 10000 data points under the default law, 15 GB at 30000) takes `batch_size=<rows>` (e.g. 1000): the matrix is walked in row slabs with the same p-values to float32 roundoff, at about 1.5x the time. Not with `weight='quadratic'`; ignored by the numpy backend.

The p-value resolution is `1 / (1 + permutations)`; each point costs O((N + M)^2 × permutations), so lower `N` or `permutations` first when the grid is large. `raddest.reg.energy.permutation_resolution` gives the floor and the spacing of the attainable p-values of any permutation count (`permutation_resolution(permutations)`), or the smallest count that can reject at a given level (`permutation_resolution(alpha=0.01)`; the same count in the one- and two-tailed modes, because the floor is the same).

## 5. Energy gradient family

```python
import jax.numpy as jnp
from raddest.api.fitter import LogLinearEnergyGrad

regressor = LogLinearEnergyGrad(xflow, yflow, seed=0)
params_hat, loss_history = regressor.fit(
    x_obs,
    y_obs,
    jnp.asarray([1.5, 0.0, 0.2], dtype=jnp.float32),  # (k, b, sig)
    N=1000,
    lr=5e-2,
)
```

The synthetic sample is generated differentiably from the parameters. The regressor's `seed` is given at construction and is the one authority over its randomness: `fit` draws every draw (flow samples, noise) from it, `covariance` evaluates on that design, and `bootstrap` derives its replicates from a child of it — so construct the regressor with a `seed` whenever the result must be reproducible; without one the regressor draws a seed at construction and records it as `regressor.seed` (repeat the regressor with `LogLinearEnergyGrad(xflow, yflow, seed=regressor.seed)`), and `fit` takes no seed. The estimator's variance has a data part scaling as `1 / M` and a simulation part scaling as `1 / (n_seeds * N)`: with few data pass several `n_seeds` (independent synthetic samples whose losses are averaged; the cost per step grows linearly) or a large `N`. adam minimizes the energy distance to the observed sample. `scale=` (a numeric vector, one positive multiplier per feature `(x, y)`) weights the features of that distance — weight `y` up to make the fit look harder at `y`; a common factor changes nothing; the scale is data, not a property of the regressor, so `covariance` and `bootstrap` do not reuse the fit's by default; `fit` records what it did as `regressor.fit_record_` (data digest, estimate, design, optimizer settings) and `covariance(x_obs, y_obs, last_fit=True)` / `bootstrap(x_obs, y_obs, last_fit=True)` take the whole record — the fitted estimator's sandwich or refits with nothing to pass back; with explicit arguments instead, both check them against the record (`check='warn'` by default: a `UserWarning` naming every difference; `'raise'`; `'skip'`). `loss_history` holds the averaged loss at every `check_per_step` steps — a flat tail means convergence, a constant high loss means a bad start or a too-small `N`. `sig` is constrained to be non-negative (`RegressorEnergyGrad.lower_bounds`): the energy distance cannot tell a scatter from its negative, and a free fit settled on either sign; `params_0` must not start below the bound, and `covariance` describes an interior optimum, not an estimate on the bound.

Uncertainty of a gradient fit, by question. The covariance matrix: `regressor.covariance(x_obs, y_obs, params_hat)` — the two-sample sandwich covariance (`data` and `simulation` parts returned separately), evaluated at the estimate on the fitting design (the regressor's `seed`; pass the same `N` and `n_seeds` as the fit, or `last_fit=True`), tens of milliseconds. The uncertainty the fit would have had at another `n_seeds` comes out of that one evaluation: `covariance(...).at_n_seeds(K)` keeps the data part and divides the simulation part by `K` (the design noise of one evaluation, within 10% at the example's `N = 2000`); `covariance(..., n_seeds=K)` evaluates on `K` designs instead. Marginal intervals by refitting: `regressor.bootstrap(x_obs, y_obs, params_hat, B=100, method='pairs')` — `B` refits on resampled data with a fresh synthetic side each time (`'pairs'`: resample the observed pairs; `'parametric'`: new data from the fitted model); use the returned normal interval around the estimate, not a percentile interval read off the pairs replicates (they are centred on the dataset's pseudo-truth, one simulation standard error from the estimate). When the simulation part dominates the sandwich, take that centre — `BootstrapResult.mean`, the replicate mean — as the point estimate: it averages the designs at no extra cost, and `BootstrapResult.mean_std` is its standard error against the truth (the sandwich's data part and the replicate std over `sqrt(B)` in quadrature, computed by `bootstrap`); both are None for the parametric bootstrap, whose replicates are centred on the single-design estimate. (`n_seeds` averages designs inside one fit at `n_seeds`-fold cost per step.) The joint confidence set with its degeneracies: `LogLinearEnergyPT(xflow, yflow, weight='permutation').confidence_set(x_obs, y_obs, box, n_grid=[11, 11, 6], alpha=0.05)` — the energy permutation test inverted on a grid around the estimate; take the axis projections as marginal intervals, widen the grid where `censored` is set, and do not read a slice through the estimate as an interval (`docs/test_inversion.md`).

## 6. Evaluation

Both tests compare a fresh synthetic sample generated at given parameters against the observed data, and they are the package's goodness-of-fit tests at the generator level (on `FlowVI` they test a single flow on its own `(value, error)` plane):

```python
D, p = regressor.ks_test((k_hat, b_hat, sig_hat), x_obs, y_obs, N=10000)
E, p, overfit = regressor.energy_test(
    (k_hat, b_hat, sig_hat), x_obs, y_obs, N=10000, permutations=200
)
```

`energy_test` is two-tailed by default: a small `p` is a misfit when `overfit` is False and overfitting when `overfit` is True — the statistic lies in the lower tail at level `alpha` (default 0.05), i.e. the synthetic sample is closer to the data than random splits of the pooled sample. The flag can only fire when `permutations >= 1 / alpha - 1` (19 at the default alpha); fewer permutations draw a warning, and `permutation_resolution(alpha=alpha)` gives the count for any level. Pass `two_tailed=False` for the one-tailed p-value alone. `energy_test` also accepts `M` (subsample size of the observed data) and `K` (repeat count, returning lists). Prefer comparing p-values between candidate parameter sets over reading one absolute p-value as verdict — for `ks_test` necessarily by default: its p is the analytic approximation of section 3, not a calibrated test. For a verdict pass `permutations=200` to `ks_test` (on the regressors and on `FlowVI`): the p-value is then the exact permutation p-value of the same statistic, one statistic evaluation per relabelling; the single-pair test on the jax device is `raddest.reg.constructor.ks2d2s_permutation_jax(x_syn, y_syn, x_obs, y_obs, permutations=200, seed=0)`. Before reading a confidence set, check the generator against the data at the estimate with one of these tests: a set that excludes a plausible parameter may be the flows' misfit, not the data. Both tests default their `seed` to the regressor's, so a call on one regressor repeats itself; pass `seed=` for another draw.

The energy distance weights the features by their spread, so an axis that spans a wider range dominates the test — on `FlowVI.energy_test`'s `(x_obs, x_err)` plane the raw units test `x_obs` almost alone. `scale` rebalances them: one positive multiplier per feature, or `scale="unit_variance"` (the test computes `1 / std` of every feature of the pooled generated-and-observed sample, so each enters with unit variance). The energy grid regressors take the same `scale` at construction (`LogLinearEnergyPT(xflow, yflow, permutations=200, scale="unit_variance")`, both backends). Take the scale from the pooled sample (the test stays exact only then) and expect a common factor on all features to change nothing.

## 7. Ranges

All regressor calls accept `x_range`, `x_err_range`, `y_range`, `y_err_range`; when None they default to the flows' fitted ranges. Pass explicit ranges when fitting on a subset region (for example excluding outliers below a flux cut) — otherwise the generator samples the full flow range and the comparison mixes regions.
