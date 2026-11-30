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

`NegLogPlus` maps a strictly positive variable to an unbounded one; use it whenever the quantity is positive (fluxes, masses, radii). Omit `transfer` for variables that can be negative. Raise `n_train` until the flow's own KS check (`flow.ks_test(v_obs, v_err, 10000)`) no longer rejects.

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

Piecewise variant: `PiecewiseLogLinearML(xflow, yflow, n_piece)` with parameter layout `(b0, x0, k_1..k_n, dx_1..dx_{n-1}, sig)` — intercept and first breakpoint, per-piece slopes, breakpoint spacings (positive), and scatter.

## 3. KS grid family

```python
import numpy as np
from raddest.api.fitter import LogLinearKS

regressor = LogLinearKS(xflow, yflow, seed=0)
params_mean, params_std, res_arr = regressor.fit(
    x_obs,
    y_obs,
    params_list=[
        np.linspace(1.0, 3.0, 10),  # k
        np.linspace(-0.5, 1.5, 10),  # b
        np.linspace(0.05, 0.2, 5),  # sig
    ],
    N=1000,
    num_process=10,
)
```

`res_arr` rows are `(k, b, sig, D, p)` — parameter values plus the KS statistic and p-value of that grid point. The zoom-in loop re-centers the grid on the p-weighted parameter mean; the returned `params_mean` / `params_std` summarize the final grid. Set `refine=False` to skip the final dense pass.

## 4. Energy grid family

```python
from raddest.api.fitter import LogLinearEnergyPT

regressor = LogLinearEnergyPT(xflow, yflow, permutations=200, seed=0)
params_mean, params_std, res_arr = regressor.fit(
    x_obs,
    y_obs,
    params_list=[
        np.linspace(1.0, 3.0, 10),
        np.linspace(-0.5, 1.5, 10),
        np.linspace(0.05, 0.2, 5),
    ],
    N=1000,
    num_process=10,
)
```

Same grid machinery as the KS family; each grid point's weight is the one-tailed permutation p-value of the two-sample energy distance between generated and observed 2D points. `res_arr` rows are `(k, b, sig, E, p)`.

Read the p-values with their floor in mind: a permutation p-value cannot fall below `1 / (permutations + 1)`, so every grid point far from the optimum shares the same p and carries no information as a weight — the weights discriminate only inside the window around the optimum where p stays above the floor, and `params_std` is a width within that window, not a confidence interval. If the whole grid sits at the floor, widen nothing — the p-weighted mean is then just the grid's center; raise `permutations`, or switch to `weight="law"` (below), or use the gradient fitter (next section), which minimizes the statistic itself and keeps its full discrimination.

`LogLinearEnergyPT(xflow, yflow, weight="law")` (both backends) replaces the permutation p-value by the rank-one law's closed-form p-value (`raddest.reg.energy.energy_null`): no permutations and no floor — beyond the permutation floor the law keeps ranking the grid points, and on the regression plane it ranks them exactly as the permutation p-value does inside the window (measured on a grid of intercept shifts, M = 500 and 2000, N = 2000, 2000 permutations), so it is the way out when the whole grid sits at the floor. It is exact only for a ridge-like pooled sample (the regression plane is one: `energy_null(gen, obs, spectrum=True)` reports `top_share` near 0.9 and `skew` near 2.8) and conservative otherwise: it guides a grid and is not a test — `confidence_set` refuses it.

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

The synthetic sample is generated differentiably from the parameters. The regressor's `seed` is given at construction and is the one authority over its randomness: `fit` draws every draw (flow samples, noise) from it, `covariance` evaluates on that design, and `bootstrap` derives its replicates from a child of it — so construct the regressor with a `seed` whenever the result must be reproducible; without one the regressor draws a seed at construction and records it as `regressor.seed` (repeat the regressor with `LogLinearEnergyGrad(xflow, yflow, seed=regressor.seed)`), and `fit` takes no seed. The estimator's variance has a data part scaling as `1 / M` and a simulation part scaling as `1 / (n_seeds * N)`: with few data pass several `n_seeds` (independent synthetic samples whose losses are averaged; the cost per step grows linearly) or a large `N`. adam minimizes the energy distance to the observed sample. `scale=` (a numeric vector, one positive multiplier per feature `(x, y)`) weights the features of that distance — weight `y` up to make the fit look harder at `y`; a common factor changes nothing; the scale is data, not a property of the regressor, so `covariance` and `bootstrap` do not reuse the fit's by default; `fit` records what it did as `regressor.fit_record_` (data digest, estimate, design, optimizer settings) and `covariance(x_obs, y_obs, last_fit=True)` / `bootstrap(x_obs, y_obs, last_fit=True)` take the whole record — the fitted estimator's sandwich or refits with nothing to pass back; with explicit arguments instead, both check them against the record (`check='warn'` by default: a `UserWarning` naming every difference; `'raise'`; `'skip'`). `loss_history` holds the averaged loss at every `check_per_step` steps — a flat tail means convergence, a constant high loss means a bad start or a too-small `N`.

Uncertainty of a gradient fit, by question. The covariance matrix: `regressor.covariance(x_obs, y_obs, params_hat)` — the two-sample sandwich covariance (`data` and `simulation` parts returned separately), evaluated at the estimate on the fitting design (the regressor's `seed`; pass the same `N` and `n_seeds` as the fit), tens of milliseconds. Marginal intervals by refitting: `regressor.bootstrap(x_obs, y_obs, params_hat, B=100, method='pairs')` — `B` refits on resampled data with a fresh synthetic side each time (`'pairs'`: resample the observed pairs; `'parametric'`: new data from the fitted model); use the returned normal interval around the estimate, not a percentile interval read off the pairs replicates (they are centred on the dataset's pseudo-truth, one simulation standard error from the estimate). The joint confidence set with its degeneracies: `LogLinearEnergyPT(xflow, yflow).confidence_set(x_obs, y_obs, params_list, alpha=0.05)` — the energy permutation test inverted on a grid around the estimate; take the axis projections as marginal intervals, widen the grid where `censored` is set, and do not read a slice through the estimate as an interval.

## 6. Evaluation

Both tests compare a fresh synthetic sample generated at given parameters against the observed data:

```python
D, p = regressor.ks_test((k_hat, b_hat, sig_hat), x_obs, y_obs, N=10000)
E, p, overfit = regressor.energy_test(
    (k_hat, b_hat, sig_hat), x_obs, y_obs, N=10000, permutations=200
)
```

`energy_test` is two-tailed by default: `p` is small both when the synthetic sample differs from the data and when it is too similar, and `overfit` is True when the statistic lies in the lower tail at level `alpha` (default 0.05) — a flag raised by parameters fitted to this same data with the energy distance, so a goodness-of-fit p-value at such parameters is not a verdict. The flag can only fire when `permutations >= 1 / alpha - 1` (19 at the default alpha); fewer permutations draw a warning, and `permutation_resolution(alpha=alpha)` gives the count for any level. Pass `two_tailed=False` for the one-tailed p-value alone. `energy_test` also accepts `M` (subsample size of the observed data) and `K` (repeat count, returning lists). Prefer comparing p-values between candidate parameter sets over reading one absolute p-value as verdict. Both tests default their `seed` to the regressor's, so a call on one regressor repeats itself; pass `seed=` for another draw.

The energy distance weights the features by their spread, so an axis that spans a wider range dominates the test — on `FlowVI.energy_test`'s `(x_obs, x_err)` plane the raw units test `x_obs` almost alone. `scale` rebalances them: one positive multiplier per feature, or `scale="unit_variance"` (the test computes `1 / std` of every feature of the pooled generated-and-observed sample, so each enters with unit variance). The energy grid regressors take the same `scale` at construction (`LogLinearEnergyPT(xflow, yflow, permutations=200, scale="unit_variance")`, both backends). Take the scale from the pooled sample (the test stays exact only then) and expect a common factor on all features to change nothing.

## 7. Ranges

All regressor calls accept `x_range`, `x_err_range`, `y_range`, `y_err_range`; when None they default to the flows' fitted ranges. Pass explicit ranges when fitting on a subset region (for example excluding outliers below a flux cut) — otherwise the generator samples the full flow range and the comparison mixes regions.
