# Change Log

## [unreleased]

### Added

- `raddest.reg.energy.energy_null(x, y, scale=None, spectrum=False)`: the permutation null of the energy distance in closed form — the observed statistic, the exact mean and standard deviation of its permutation distribution (from three sums of the double-centred pooled distance matrix, exact for any two samples at any size), the standardized statistic `z`, the rank-one law's p-value `chi2.sf(1 + sqrt(2) z, 1)` (no permutation floor; exact for a ridge-like pooled sample, conservative otherwise), and with `spectrum=True` the predicted skewness, kurtosis, the first eigenvalue's share, and the skewness-matching degrees of freedom. `weight="law"` on `construct_energy_compare`, `construct_energy_compare_jax`, and the energy grid regressors (`LogLinearEnergyPT(..., weight="law")`, both backends) weights the grid by that p-value instead of the permutation p-value — no permutations; on the regression plane it ranks a grid exactly as the permutation p-value does within the permutation floor and keeps resolving below it (Spearman 1.00 in the window, 35 grid points at the floor resolved to z from 11 to 379 on a grid of intercept shifts at M = 500 and 2000, N = 2000). `confidence_set` refuses `weight="law"`. The theory document's asymptotic mean and sd of the null gained the factor of n its inline formulas were missing (the large-n forms were right).
- `scale` on the gradient fit: `EnergyLoss` and `construct_energy_loss` take one positive multiplier per feature `(x, y)`, a numeric vector applied to both samples before the distances, and `RegressorEnergyGrad.fit` forwards it and records it as `fit_scale_`; `covariance` and `bootstrap` reuse the scale of the last fit by default (a different scale defines a different estimator) and take `scale` to override it. A common factor scales the loss, its gradient, its scores, and its Hessian alike and leaves the estimate and the sandwich unchanged; different multipliers decide which feature's misfit the loss weights (with the `y` weight at 0.05 a wrong intercept costs under 2% of its unscaled excess loss on a linear model, since only `y` depends on the parameters there). The `"unit_variance"` preset is refused on the loss: the synthetic sample moves with the parameters, so a pooled-sample scale would make the metric depend on them. The theory document records the float32 noise of the sandwich this surfaced — on the test-suite mock the float32 Hessian and scores deviate from a float64 evaluation of the same design by up to 6% and 5%, the standard errors by 0.2–2%, and the small off-diagonal entries by 10–20%.
- `raddest.reg.energy.permutation_resolution`: the p-value floor of the energy permutation test in both directions and for either mode. Given a permutation count, `permutation_resolution(permutations, two_tailed=False)` returns `(permutations, p_min, step)` — the smallest p-value the count can return, `1 / (1 + permutations)`, which is also the smallest level at which the test can reject, and the spacing of the attainable p-values near that floor (`1 / (1 + permutations)` one-tailed; `2 / (1 + permutations)` two-tailed, because the doubled tail count leaves only odd numerators while the `+1` is not doubled); given a level, `permutation_resolution(alpha=alpha)` returns the smallest count that can reject there (19 at 0.05, 9 at 0.1; the same count in both modes, since the floor is the same) with that count's floor and step. The two-tailed test's overfit-flag warning is computed through it.
- `docs/theory.md`: the statistical basis of the energy-distance machinery — the generator's model, the energy distance and its U-statistic loss, the exact permutation test (p-value floor, two-tailed mode and overfit flag, chunked mode, scale), the permutation null as a degenerate U-statistic quadratic form with closed-form mean and sd, the rank-one law and the regime it holds in, the first-order expansion behind the sandwich covariance and its Hoeffding-projection scores, the two bootstraps and their centring, the test-inversion confidence set and the projection-versus-slice distinction — each empirical statement with its measurement, a limitations section, and references; linked from the README.
- Uncertainty of the energy-gradient fit, as three methods. `RegressorEnergyGrad.covariance(x_obs, y_obs, params)` returns the two-sample sandwich covariance `H^-1 (S_data / M + S_sim / N) H^-1` of the fitted parameters as a `SandwichCovariance` (`cov`, its `data` and `simulation` parts, `std`): `H` is the Hessian of the (averaged) energy loss at the estimate, `S_data`/`S_sim` the covariances of the per-point scores of its gradient — its Hoeffding projections onto the observed and the synthetic points, the within-synthetic term entering with factor 2; `EnergyLoss` exposes `hessian`, `scores`, and `sandwich` for one design, and pairs whose float32 squared distance cancels to the floor get zero weight as in the loss gradient. On the example mock (M = N = 1000) the sandwich's standard deviations are 0.084 / 0.069 / 0.016 against an empirical spread of the estimates of 0.081 / 0.069 / 0.017 (200 records; ratios 0.94 / 0.99 / 1.09 within the Monte Carlo error), the data and simulation parts equal, the normal 95% intervals covering 0.955 / 0.945 / 0.935, one evaluation 50 ms against 1.2 s for the fit. `RegressorEnergyGrad.bootstrap(x_obs, y_obs, params, B=100, method='pairs')` refits `B` times with a fresh synthetic side per replicate — the simulation part of the variance is carried, where refits that keep one synthetic sample give an interval for that sample's minimizer — on data resampled by `'pairs'` (the observed pairs with replacement, no model assumption) or `'parametric'` (new data from the fitted model), and returns the replicates, their standard deviation, and the normal interval around the estimate; a pairs replicate distribution is centred on the dataset's pseudo-truth (one simulation standard error from the estimate), so percentile intervals must be recentred. Measured: replicate standard deviations 0.082 / 0.067 / 0.016 (pairs) and 0.085 / 0.070 / 0.015 (parametric) at B = 40, normal-interval coverage 24 / 23 / 24 and 25 / 25 / 25 of 26 records, 1.3 s per replicate (pairs 4% more, from more optimizer steps), 63% distinct points per resample with no effect on the spread. `RegressorEnergyPT.confidence_set(x_obs, y_obs, params_list, alpha=0.05)` inverts the one-tailed energy permutation test on a fixed grid (the grid evaluation of `fit`, without zooming) and returns the exact joint confidence set `{theta : p(theta) > alpha}` with its axis projections (marginal intervals, wider than a one-parameter interval) and `censored` flags for the axes on which the set reaches the grid boundary.
- `scale` on the energy test: `raddest.reg.energy.energy_test` and `energy_test_jax` take one positive multiplier per feature (shape `(D,)`), applied to both samples before the distances; `FlowVI.energy_test` and `RegressorBase.energy_test` forward it. The default None keeps the previous behavior. The energy distance weights the features by their spread, so an axis spanning a wider range dominates the test: on the flow's `(x_obs, x_err)` plane the raw units make it a one-dimensional test on `x_obs` (power 0.07 against a 20% error-scale misspecification at M = N = 1000, 200 permutations, against 0.99 with `x_err` weighted up 4x and 1.00 at unit variance), while on the regression plane the raw coordinates already sit near the power peak for y-dominated alternatives (b shifted by 0.05: 0.695 against 0.575 at unit variance) and unit variance trades that for power against x alternatives (0.575 against 0.460). A common factor on all features leaves the p-value unchanged (the statistic and every permutation scale together), and a scale computed from the pooled sample keeps the permutation test exact; no scale is best against every alternative — the choice names the alternative the test should see.
- `raddest.x_xerr.gen_xobs_trans` takes `on_short` (also forwarded by its transform wrappers, `raddest.reg.mock.gen_xy_obs_prepare`, and `FlowVI.sample`): `'truncate'` (default) keeps the previous behavior — when fewer than N of the 2N drawn flow samples lie inside the configured range, fewer than N points are returned silently — and `'raise'` raises ValueError naming the in-range count instead.
- Two-tailed energy test with an overfit flag. `raddest.reg.energy.energy_test` and `energy_test_jax` take `two_tailed` (default False): the p-value doubles the smaller tail of the permutation null, and a third value, `overfit`, is returned — True when the statistic lies in the lower tail at level `alpha` (default 0.05), i.e. the two samples are closer than random splits of the pooled sample, the signature of a generator that reproduces the data it was fitted on. `FlowVI.energy_test(x_obs, x_err)` is new (the `ks_test` counterpart on the `(x_obs, x_err)` plane) and `RegressorBase.energy_test` is two-tailed by default; both return `(E, p, overfit)` per iteration (`two_tailed=False` returns `(E, p)`). The grid fitters' weights stay one-tailed and offer no option. The energy example notebook's test cell unpacks the three values and prints the flag, and its outputs are re-executed.
- CI: a `lint` job running `ruff check .` as a required gate next to the test matrix (ruff pinned to the version the dev environment uses, so a new ruff release cannot flake the gate), and the first full CI exercise of the test workflow: the py3.9 leg pins `ubuntu-24.04` (ubuntu 26.04 has no setup-python 3.9 distribution), the `ndtest` git dependency builds with `--no-build-isolation` plus pre-installed `numpy`/`charset_normalizer`/`meson`/`ninja` (its `setup.py` imports numpy with no `pyproject.toml`, its f2py extension takes the meson backend on current runners, and numpy's f2py reads Fortran sources as ASCII without charset_normalizer while `maxdist.f90` carries a UTF-8 comment), and the Windows leg is dropped until ndtest's f2py build works under the meson backend there (its build script moves a `.libs` directory that backend never creates).
- The test suite's `XLA_PYTHON_CLIENT_MEM_FRACTION` (full-device jax preallocation) is now a default instead of a hard assignment: an externally exported fraction wins, so the suite can run on a shared GPU.
- `docs/regressors.md`: the `raddest.api.fitter` class hierarchy as a mermaid diagram, read along its two axes (fit strategy: ML / grid-plus-statistic / energy gradient; model family: loglinear / saturated / piecewise / student-t / linear), with a module map of where the regression building blocks live; linked from the README.
- All seven example notebooks are verified by full end-to-end execution and the failures repaired: the piecewise and saturation notebooks call the keyword-only model functions in their keyword forms (`piecewise_linear`, `saturated_linear`, `saturated_linear_smooth(_jax)`; star-unpack call sites rewritten), the removed `PiecewiseLogLinearML(is_fixed=...)` idiom is replaced by its `A_eq`/`b_eq` hyperplane equivalent, `fit_x_xerr.ipynb` imports `FlowVI` from `raddest.api.flowvi`, the saturation notebook's MCMC walker init caps the Hessian-based sigma band (its `(x0, x1)` are weakly identified and produce NaN std entries), and every notebook's CUDA device cell uses `os.environ.setdefault` so an externally selected GPU wins over the old hardcoded index (the energy notebook does the same for `XLA_PYTHON_CLIENT_MEM_FRACTION`).
- Cross-backend parity tests for the jax and numpy engines: same-data statistic/p-value agreement of `energy_test` vs `energy_test_jax` (identical samples, fully shifted samples, same-distribution p-values within Monte-Carlo noise, asymmetric sample splits), the numpy grid compare vs the jax grid compare on identical inputs (the jax statistic must fall inside the numpy noise-realization band), and a `LogLinearEnergyPT` fit through both backends on shared flows and data (grid points identical, stat columns correlated > 0.995, `params_mean`/`params_std` agreeing within calibrated tolerances).

### Changed

- The examples fix their randomness and were re-executed: the mock data are drawn from `numpy.random.default_rng(0)` and every random call passes a seed (`seed=0` on the flow fits, the tests, the ML fits, the Sobol scrambles, the MCMC, the shrinkage; the saturation example's custom scatter function takes `rng`). The energy example's gradient fit uses `seed=18`, a seed whose deviation from the truth is typical of a fit at those settings — over 41 seeds at the example's scale the seed-to-seed sd is 0.087 / 0.069 / 0.018 in `(k, b, sig)`, seed 0 sits at (+0.1, −0.8, +1.4) sd and seed 18 within 0.2 sd on every parameter (fitted 1.286 / 0.112 / 0.204 against 1.3 / 0.1 / 0.2) — so the example shows the method's typical accuracy rather than one lucky or unlucky design. `seed=0` remains a valid choice; a fixed seed is what matters.
- `scale="unit_variance"` is a preset of every energy test: `energy_test`, `energy_test_jax` (and through them `FlowVI.energy_test`, `RegressorBase.energy_test`), `construct_energy_compare`, `construct_energy_compare_jax`, and `LogLinearEnergyPT`/`RegressorEnergyPT` (`scale=` at construction, both backends) resolve it to `1 / std` of every feature of the pooled sample, computed inside the test on the pooled sample — so the test stays exact and each feature enters with unit variance; the jax grid backend computes it per grid point on the device, since the synthetic sample depends on the parameters. A numeric vector and None behave as before; an unknown string raises, and the preset raises on a feature of the pooled sample without spread. Default remains None (raw units): on the regression plane the raw coordinates already sit near the power peak for y-led alternatives, so the preset trades that for power against x-led ones.
- `seed` reaches every remaining random draw of the package, None (fresh randomness) by default. `FlowVI.fit(seed=)` fixes the fit's random steps — the pre-training's batching, the noise of a 'poisson', 'SNR', or 'auto' shrinkage guess, the random initialization of a flow built by the fit, the sample of the initialization check, and the QMC nodes of `int_method='qmc'` — through child seeds (the full training is a full-batch loop with no randomness); `nf_fit_general`, `flow_params_init`, `construct_x_xerr_w`, `get_ext_w_qmc`, `get_ext_w_2d_qmc`, `shrink_data`, `shrink_possion`, `shrink_SNR`, and `err_add_noise` take `seed` accordingly. `raddest.reg.map.get_xyw_trans` drew the 20000-point `yflow` sample behind its p(y) KDE with a hard-coded seed 0; it now draws fresh by default and takes `seed`, forwarded by the ML regressor's `get_ext_data`, `log_likelihood`, `log_posterior`, `get_cov`, and `fit` (whose Hessian is now evaluated on the integration design the trainer optimized on, instead of on a second draw), by `get_posterior_qmc` (also seeding the Sobol scramble), and by `get_posterior_mcmc` (seeding emcee's moves through the sampler's `random_state`; a sampler passed in keeps its own). The mock helpers `gen_xy_obs_loglinear(_neglogplus)` take `seed`, `loglinear_x2y`, `get_ks_reg_loglinear`, and `compare_loglinear` take `rng`. `FlowVI.log_likelihood(qmc=True)` takes `seed` for the scramble. Not seeded: the `nboot` bootstrap inside ndtest's `ks2d2s`, which draws from numpy's global RNG. The seed helpers `spawn_rngs` and `fresh_seed` live in `raddest.tools` (with the new `int_seeds` for libraries that take an int). The test fixtures fit their flows with `seed=0`, so the session flows stay identical across processes.
- `seed` defaults to None — fresh randomness — on every energy-machinery entry point: `energy_test_jax`, `construct_energy_compare_jax`, `EnergyLoss`/`construct_energy_loss`, `RegressorEnergyGrad.fit`, `.covariance`, `.bootstrap`, and the `seed` of `RegressorEnergyPT`/`LogLinearEnergyPT`. A fixed default (0) pinned every default fit to one synthetic design, and a single design's minimizer sits about 0.7 standard errors from the value the estimator averages over designs — on the example notebook's flow pair that one design happened to sit 2 sd from the truth in k and b, so a default point estimate looked poor with no signal. `fit` now records its effective seed as `fit_seed_` (a fresh int when `seed` is None; a Generator is consumed for one int seed), and `covariance(seed=None)` reuses it, so the sandwich is evaluated on the fitting design: evaluated at a point one design-sd away from a design's own minimum — what a fresh design gives — the curvature along the flat directions is systematically too small and the sandwich overestimates the variance by a median factor of 12 on the example mock. `bootstrap` draws fresh designs per replicate as before. Pass `seed=` for a reproducible fit; the examples and the tests do.
- `raddest.reg.energy.energy_test_jax`, `energy_distance_jax`, `EnergyLoss` (hence `construct_energy_loss` and the `RegressorEnergyGrad` fit) compute in the dtype of their inputs instead of forcing float32: with jax's 64-bit mode on (`jax.config.update("jax_enable_x64", True)` before any jax array exists) and float64 data they run in float64 — the squared-norm identity of `_jax_cdist_sq` has an absolute error of about `(‖x‖² + ‖y‖²)·2⁻²⁴` in float32, about 1e-4 at coordinate scale 30, where a pair closer than 3e-3 computes to zero two thirds of the time and the jax statistic agrees with float64 to 2e-4 relative at M = N = 1000, against 3e-9 in the float64 route. Without the mode jax casts every array to float32 as before, so nothing changes for the default user; the docstrings of `_jax_cdist_sq`, `energy_test_jax`, and `EnergyLoss` state the float32 resolution, how each path handles the cancelled pairs, and the route to float64. The jax grid backend keeps float32 whatever the mode.
- The conditional generator built by `construct_generator_cond` hands its `rng` to a scatter function only when that function declares an `rng` parameter; a scatter function that merely accepts `**kwargs` no longer receives it and keeps drawing from numpy's global RNG (as a function without `rng` always did). Whether a `**kwargs` function would use a generator passed to it cannot be read off its signature, so the seeded path is limited to functions that name the parameter.
- The configured ranges are closed intervals on every path. `gen_xobs_trans` (hence `FlowVI.sample` and `gen_xy_obs_prepare`) and `get_xyw_trans` filtered with strict inequalities while `construct_x_xerr_w` and the shrinkage pre-fit used closed ones, so a point exactly on a range bound was dropped by one path and kept by the other; the two strict paths now include the bounds. For continuous samples this is a measure-zero change.
- The two-tailed energy test warns when `permutations < 1 / alpha - 1` (19 at the default `alpha` = 0.05): the lower-tail p-value cannot fall below `1 / (1 + permutations)`, so below that count the overfit flag can never fire. The check runs in `energy_test` and `energy_test_jax` (through `permutation_resolution`), not in the p-value assembly, and does not touch the permutation arithmetic.
- The test suite's `XLA_FLAGS` defaults to `--xla_gpu_autotune_level=0` (through `setdefault`, so an exported value wins): XLA's compile-time autotuner can pick different kernels in different GPU processes, so the session fixtures' fitted flows — and with them the parity tests' inputs — differed from run to run (fit parameters by 1–3%); with the autotuner off the fixture flows are bitwise identical across processes at no measurable cost. Fits outside the suite keep XLA's default autotuning.
- The jax grid backend draws independent scatter and observation noise for every grid point (a fresh block per grid evaluation, reproducible from `seed`) instead of sharing one fixed realization across the whole grid; the permutation masks stay shared. One shared realization moved every grid point's statistic coherently with that draw: the fit-to-fit spread of the grid's mean statistic across seeds was 3.2–4.7%, three to nine times the numpy backend's own, and the backend parity test's tolerances had to be widened to 8% to absorb it. With per-grid-point noise the two backends' spreads match (0.2% against 0.1% on shared synthetic inputs; 1.9% against 3.3% with fresh inputs), at a cost of 2% per grid point at the notebook scale (2000 + 4000 points) and 17% at the test fixture's scale. `RegressorEnergyPT` and `LogLinearEnergyPT` take `seed` (default None: fresh randomness, fixed at construction) for the jax backend's draws. Per-grid-point permutation masks were measured as well: no further reduction of the spread at twice the fit time, so the masks stay shared.
- `RegressorGrid.fit` takes `seed` for the synthetic-side inputs shared by every grid point (the x draw with its observation noise and the y error-matching table), so the two backends can be compared on identical inputs; the numpy backend's per-grid-point noise and permutation draws still come from numpy's global RNG. `TestBackendFitParity` runs both backends on shared inputs and its tolerances are recalibrated from the engines' own spreads: stat correlation 0.995 (was 0.99), mean-statistic gap 1% (was 8%), `params_mean`/`params_std` agreement 0.04 / 0.03 / 0.01 (was 0.08 / 0.05 / 0.02), against spreads of 0.998 and 0.3–0.45% (the inconsistent clip bounds it guards against still move the mean statistic by 17–21%).
- `seed` now reaches every random draw of the synthetic side. `gen_xobs_trans` drew its flow sample with a hard-coded seed 0 and its observation noise from numpy's global RNG, so `LogLinearEnergyGrad.fit(seed=...)` fixed only two of the draws and repeated fits with the same seed were not reproducible. `gen_xobs_trans` (and its transform wrappers), `gen_xy_obs_prepare`, `FlowVI.sample`, `RegressorBase.sample`, and the `ks_test`/`energy_test` methods of both classes take `seed` (an int, a Generator, or None for fresh randomness): with a seed the flow draws, their observation noise, the scatter, the observation-subset selection, and the permutations are all reproducible. The library scatter functions in `raddest.reg.mock` accept an `rng`, and the conditional generator built by `construct_generator_cond` takes `rng` and hands it to a scatter function that declares an `rng` parameter. By default (`seed=None`) the flow draw is now fresh on every call instead of repeating the seed-0 draw. The numpy grid backend's per-grid-point noise still comes from the global RNG.
- `RegressorEnergyGrad.fit` takes `n_seeds`: the energy losses of `n_seeds` independent synthetic designs (each of `N` points, drawn from `seed`) are averaged, and `loss_history` records the average. The estimator's variance has a data part scaling as `1 / M` and a simulation part scaling as `1 / (n_seeds * N)`; at `M = N = 1000` the seed-to-seed standard deviation of the fitted parameters falls as `1 / sqrt(n_seeds)` (0.065 / sqrt(n_seeds) in k over 100 designs; a first 3-datasets × 6-designs measurement happened to give 0.072 → 0.016, a six-design fluctuation), at a cost growing linearly with `n_seeds`.
- The jax energy paths compile once instead of on every call. `raddest.reg.energy.energy_test_jax` runs a module-level jitted kernel (compiled once per sample shapes and permutation count): a repeated 200-permutation test on 2000 + 4000 points takes 5 ms instead of 3–4 s. `construct_energy_loss` returns an `EnergyLoss` instance whose loss and its `value_and_grad` run through module-level jitted kernels that take the fixed inputs as arguments, so `RegressorEnergyGrad.fit` no longer recompiles per call (a repeated fit compiles nothing; loss, gradient, and a 300-step Adam trajectory agree with the per-call compilation to float32 precision). `FlowVI.log_likelihood` builds its jitted likelihood once per flow object instead of per call (a repeated evaluation takes 9 ms instead of about 1 s) and rebuilds it when the `flow` attribute is replaced.
- `raddest.reg.energy.energy_test` (numpy) evaluates all permutations of the pooled distance matrix as one mask quadratic form (`masks @ d`, a block of permutations per matmul) instead of re-indexing the matrix once per permutation. The statistic is unchanged — the mask form reproduces the re-indexed block sums to 2e-14 absolute on the same splits, and the observed statistic keeps its exact previous arithmetic — and a 200-permutation test drops from about 0.35 s to 7 ms at sample sizes (300, 400) and from 23 s to 0.07 s at (1000, 2000) (CPU).
- Every flow raddest builds pins its latent distribution to `pzflow.distributions.CentBeta13(2, 5)` (a centered Beta(13, 13) on (−5, 5) per input dimension) instead of inheriting pzflow's default, which changed from `Uniform` to `CentBeta13` between pzflow 3 and 4: python 3.9 (pzflow 3) and python >= 3.10 (pzflow 4) users now fit the same family of flows. At short training budgets the pinned latent fits markedly better (the test fixture's forward 2D-KS p-value is 0.1 against 0.000 with Uniform); at full budgets both latents give equivalent fits. A flow passed to `FlowVI` keeps its own latent, and a saved `FlowVI` keeps the latent it was fitted with.
- The KDE evaluation inside the `(obs, err)` integration (`raddest.reg.map.get_xyw_trans`) batches by default: `kde_batch_size` declares its bounded default (10000) in the signature of `get_xyw_trans` and every caller that forwards it (`RegressorML.get_ext_data`), replacing the `None` alias that silently meant the same 10000; an explicit `None` means one unbatched call over all points (`raddest.reg.map.kde_pdf_batch` takes `batch_size=None` as a single batch). The unbatched evaluation materializes a ~28 GB pairwise buffer inside XLA on CPU (the 20000-point KDE dataset against the integration grid) where the GPU path fuses it away; the batched default keeps the buffer ~1.6 GB with identical results.
- The `jnp.clip` call sites in `raddest.tools` use the current `min`/`max` keyword names: the old `a_min`/`a_max` names are removed in the jax versions the py3.13 stack resolves (jax 0.12), which failed four integration-grid tests there (0.4.30 accepts both).
- `requirements-dev.txt` no longer depends on `pted`: the energy statistic is checked against recorded reference values in `test/data/energy_reference_pted.json` — a header names the generator (pted 1.4.1, numpy 1.26.4) and the exact recipes, so the numbers can be regenerated — instead of live differential parity against the package, whose later versions forked (>= 1.5 drops the chunked mode and switches the statistic to the U form, and needs python >= 3.11). The CI pre-install of pted's build requirements goes with it.
- The repo's last `ruff` finding — the `F821` on `PiecewiseLogLinearStudentTML`'s not-yet-implemented `piecewise_linear_studentT_step_factory` — is silenced with a reasoned `# noqa: F821` at the site, so `ruff check` passes clean; implementing or removing the dead-code pair (with `MyPchipInterpolator`'s unreachable inverse, which ruff cannot see) stays deferred in TODO.md.
- `RegressorKS` is split into `RegressorGrid` — the statistic-agnostic zoom-in grid machinery, whose `compare_constructor` now defaults to None with a clear `fit` error when no statistic is bound — and a thin KS-specific `RegressorKS(RegressorGrid)` layer binding `construct_ks_compare`. `LogLinearKS`/`LinearKS` inherit the KS layer (behavior unchanged), and `RegressorEnergyPT` inherits `RegressorGrid` directly instead of riding the KS name. The `fit` docstring's statistic references are neutralized accordingly.
- `raddest.api.post_processer` is renamed to `raddest.api.post_processor` (the module filename was misspelled); the test file renames with it.
- `raddest.GaussHermiteQuadrature` is renamed to `raddest.gauss_hermite_quadrature` (PEP 8 module naming); the class name is unchanged.
- `raddest.reg.ks` is split: the statistic-agnostic machinery — the scatter families (`linear_scatter`, `loglinear_scatter(_student_t)`) with their conditional generators and the flow-pair mock draws (`gen_xy_obs_prepare`, `gen_xy_obs_loglinear(_neglogplus)`, `loglinear_x2y`) — moves to the new `raddest.reg.mock`, imported by every regressor family; the `parser_anylinear` / `print_mean_std_loglinear` grid helpers join the grid machinery in `raddest.grid_search`; `raddest.reg.ks` keeps only the KS comparators (`get_ks_reg_loglinear`, `compare_loglinear`).
- Lint no longer selects PLR0913 (too-many-arguments): estimator and training interfaces in this repo legitimately carry one slot per physical knob, so the rule only produced blanket waivers; the 27 `# noqa: PLR0913` comments (and their reason blocks) are removed and `ruff.toml` drops the rule and its `max-args` setting.
- All relative imports are converted to absolute (`from raddest.x import ...`, `from utils.tools import ...` in the example helpers, 13 sites) and TID252 (ban relative imports) is selected in `ruff.toml` to keep the repo absolute.
- The whole repository is formatted with `ruff format` (double quotes, 100 columns): package, tests, example helpers, and the Python code blocks embedded in `README.md` and the shipped `raddest-regression` skill's method guide; `ruff format --check` is clean.
- `example/utils` (notebook helpers) gains type annotations, docstrings, and package/module docstrings; `setup.py` a module docstring.
- Package misc: module docstrings for `raddest`, `raddest.GaussHermiteQuadrature`, `raddest.interpolator`; type annotations and docstrings in `raddest.interpolator` (its known dead reference stays recorded in TODO.md) and the jit closures of `raddest.x_xerr`.
- `raddest.api.flowvi`: `FlowVI.__init__` takes `transfer_params` and the bounds keyword-only, `fit` takes everything after the data pair keyword-only, `sample` takes the ranges keyword-only, and `ks_test` takes everything after the data pair keyword-only. `raddest.api.utils` and `raddest.api.post_processer` gain type annotations and docstrings; all four modules gain module docstrings. The example notebooks are updated to the keyword forms (27 call sites).
- `raddest.api.fitter` public methods take their control options keyword-only: `RegressorBase.sample` (ranges), `ks_test`/`energy_test` (everything after the observed pair), `RegressorML.get_ext_data` (everything after the data quartet), `RegressorML.fit` (`params_0` and optimizer options), `get_posterior_qmc` (`l_bounds`/`u_bounds`/`m`), `PiecewiseLogLinearML.__init__` and `PiecewiseLogLinearStudentTML.__init__` (everything after `n_piece`), and `LogLinearEnergyPT.__init__` (everything after the two flows). Type annotations, class/method docstrings, and a module docstring throughout. The single known F821 (`piecewise_linear_studentT_step_factory`) stays recorded in TODO.md for the next round.
- `raddest.grid_search`: `zoom_in_grid` takes `print_mean_std` (and the loop options, as before) keyword-only, and `gen_new_grid_quantile` mirrors `gen_new_grid_mean_std` with all options keyword-only; type annotations and docstrings throughout, module docstring.
- `raddest.tools`: `get_ext_w_2d_from_edge` takes the two edge arrays keyword-only and `get_ext_w_2d_inter_grid` takes `k` keyword-only; type annotations and docstrings throughout, module docstring.
- `raddest.transfer`: `Transfer.__init__` takes `params_estimator` and `name` keyword-only, and the `_combined` composition helpers take their component callables keyword-only (no external call sites affected). Type annotations and docstrings throughout the module.
- `raddest.x_xerr` functions take only their leading pair positionally and everything else keyword-only: `nf_fit_frame` (data triple + params + optimizer positional, callables and convergence controls keyword-only), `construct_x_xerr_w` / `flow_params_init` (`x_obs`, `x_err` positional), `get_uv_min_max` (bounds positional), and `gen_xobs_trans(_log_rotation/_neglogplus/_neglogplus_xshift/_xshift_neglogplus)` (`flow`, `N` positional; range bounds and transform params keyword-only). Type annotations, docstrings, module docstring.
- `raddest.reg.energy` compare/loss constructors take `y_kdt`/`y_err_kdt` (and for `construct_energy_compare` also `x_obs`/`y_obs`/`permutations`) as keyword-only, matching the `construct_ks_compare` protocol: `construct_energy_compare`, `construct_energy_compare_jax`, `construct_energy_loss`.
- `get_xyw_trans` now takes only the four data arrays (`x_obs`, `y_obs`, `x_err`, `y_err`) positionally; `flowx`, `flowy`, the four range tuples and all remaining options are keyword-only. The integration dispatch (`auto`/`ghq`/`qmc`/`grid`/`qgrid`/`inter_grid`/hybrids) is factored into helpers inside `raddest.reg.map`, and the module gains type annotations and docstrings.
- `shrink_data` takes only (`x_obs`, `x_err`) positionally; `method` and the remaining options are keyword-only. The method dispatch and the `auto` model-selection loop are factored into helpers inside `raddest.shrink`, and the module gains type annotations and docstrings.
- `raddest.reg.ks` sample-generation and comparison functions take only the leading flow pair (or sample-array group) positionally; the four range tuples, model parameters, and options are keyword-only: `gen_xy_obs_prepare`, `loglinear_x2y`, `gen_xy_obs_loglinear(_neglogplus)`, `get_ks_reg_loglinear`, `compare_loglinear`. Type annotations and docstrings throughout.
- Model-parameter functions in `raddest.reg.func` / `raddest.reg.func_jax` now take the input array positionally and every model parameter keyword-only: `saturated_linear`, `saturated_linear_smooth` (+ jax twins), `get_saturated_pars`, and the closures returned by `generate_piecewise_linear(_jax)`. In `raddest.reg.constructor`, the `trainer` loop's optimizer options (`lr`, `n_step`, `atol`, `rtol`, `verbose`), `generator_cond`'s `y_min`/`y_max`, and `construct_ks_compare`'s `x_obs`/`y_obs` become keyword-only; the `compare_constructor` subclass protocol documented in `raddest.api.fitter` is updated to match. All three modules gain type annotations and docstrings.

### Fixed

- `fit(seed=...)` on the numpy grid backend (`LogLinearEnergyPT(backend='numpy')`, `LogLinearKS`, `LinearKS`) fixes every grid point's own draws as well: each zoom-in round and each grid point receives a child seed of the `fit` seed (`SeedSequence.generate_state`), which feeds the point's scatter, observation noise, and permutations, so two fits with the same seed are identical to the last bit whatever numpy's global RNG holds. Previously only the shared inputs (the x draw and the y error-matching table) were fixed and the per-point draws came from the global RNG and a fresh generator. The compare closures of `construct_energy_compare` and `construct_ks_compare` take the keyword `seed` (not passed when `fit` has none); without a seed neither the generator nor the test receives an `rng` keyword, so a generator callable without `rng` keeps working. The shared inputs now draw from a child of the `fit` seed, so their values for a given seed differ from earlier versions. The jax backend is unchanged (its per-point noise comes from the constructor `seed`).
- The numpy grid backends (`LogLinearEnergyPT(backend='numpy')`, `LogLinearKS`, `LinearKS`) clip the synthetic y of every grid point to the configured y range — the bounds `sample`, `energy_test`, and the jax backend already used — instead of the min/max of the `y_kdt` draw: `fit` passes `y_min`/`y_max` through the `compare_constructor` protocol, and `construct_energy_compare` / `construct_ks_compare` forward them to the conditional generator (keyword-only; `None` keeps the generator's default, so direct callers see no change). The two energy backends disagreed by 17–21% in mean statistic on any well-fitted flow, whose samples stay inside the configured range; on python >= 3.10, where the resolved pzflow's default latent fits the test fixture well, the backend parity test failed. Grid points whose synthetic y ran beyond the `y_kdt` range get a different statistic in the numpy grid searches. The parity test's tolerances are recalibrated from both engines' own noise spread over six noise seeds each (the jax engine's fixed realization sets the band): mean-statistic gap 8% (was 5%), stat correlation 0.99 (was 0.995), `params_mean`/`params_std` agreement 0.08 for k (was 0.05). A custom `compare_constructor` must accept the two keyword arguments.
- `FlowVI.load` reads a saved `FlowVI` folder under either pzflow major regardless of which major saved it. pzflow >= 4 removed the constructor's `file` keyword (every load raised `TypeError` on python >= 3.10, where pip resolves pzflow 4), so the loader goes through `Flow.from_file` when it exists and the `Flow(file=...)` form otherwise; and pzflow 4 saves the pickled `Flow` object where pzflow 3's loader expects a plain state dictionary (`TypeError: 'Flow' object is not iterable`), so on pzflow 3 the object is unpickled and the flow rebuilt from its state dictionary. The unpickling relies on the jax and numpy pickle helpers the file references resolving on the loading side (verified for jax 0.4.30 / numpy 1.26 reading a file written by jax 0.12 / numpy 2); a flow saved from GPU-resident arrays under pzflow 4 was not exercised. A fixture folder saved by pzflow 4.0.0 ships with the tests.

## 0.10.0 - 2026-10-29

### Added

- JAX grid backend for energy-test fitting: `LogLinearEnergyPT(backend='jax')` evaluates the whole parameter grid in a single jax process with vectorized permutations, instead of one worker process per grid point; the numpy backend remains the default. `raddest.reg.energy.energy_test_jax` exposes the vectorized test on its own.
- Chunked estimation for the energy test (`chunk_size`/`chunk_iter` in `energy_test`, `construct_energy_compare` and `LogLinearEnergyPT`): each energy distance is estimated on random sub-samples, mirroring `pted`'s chunked mode, for large samples.
- `RegressorEnergyPT` grid-search strategy class; `LogLinearEnergyPT` now composes it (no longer a `LogLinearKS` subclass; constructor unchanged).
- Energy-distance fitting methods: grid search on energy-test p-values (`LogLinearEnergyPT`) and gradient descent on the energy distance (`LogLinearEnergyGrad`), with `energy_test` evaluation on `RegressorBase`.
- A Claude Agent Skill (`raddest-regression`) shipped as package data; `python -m raddest.skills` prints the deployment guide.
- Example notebook `example/fit_loglinear_energy.ipynb` covering both energy optimizers and both grid backends.
- GitHub Actions CI running the fast test subset (`pytest -m "not slow"`) on ubuntu/macos/windows; heavy end-to-end fitting tests carry the `slow` marker.
- `--cuda-device` pytest option selecting the test GPU (default `0`, comma lists allowed).

### Changed

- `get_shift` accepts `'histogram'` (the previous `'histgram'` spelling is removed) and raises `ValueError` for unknown methods instead of returning `None`.
- `FlowVI.fit` builds its default `optax.adam(1e-3)` optimizer per call (previously a single optimizer created at import time was silently reused).
- Notebooks are normalized by nbstripout on `git add`: code and outputs are kept, metadata and execution counts are stripped.
- Deal with jax array in `shrink_data`
- Fix import error in example notebook

## 0.9.0 - 2025-06-26

### Added

- `construct_x_xerr_w` support new integration method `inter_grid`
- `get_posterior_mcmc` for `RegressorML`
- `SaturatedLogLinearML`
- `PiecewiseLogLinearML`
  - Allow linear equation constrain
  - Allow Student's T distribution
- Remove 'Regressor' in the name of each pre-defined ML and KS based regressors.

### Changed

- `construct_x_xerr_w` use `int_method` argument to replace previous `qmc`

## 0.8.0 - 2024-11-27

### Added

- `get_xyw_trans` support new integration method
  - `grid`, `qgrid`, `auto`, `ghq+qgrid`, `inter_grid`
- `flow_params_init` support
  - guess x by different method (supported by `shrink.shrink_data`)
  - allow `derive_uv_bounds` 
- `README`:
  - bib Citation
  - Acknowledge to multivariate Gauss Hermite quadrature Implementation

### Changed
- `get_xyw_trans` and `RegressorML.get_ext_data` argument `use_qmc`(bool) replaced by `int_method`(string) 
- Split `FlowVI` to `api/flowvi.py`, but can also be imported from `fitter.py`
- `construct_x_xerr_w` set the weight of points out of given range to 0, as 2d case.
- `Transfer` add `name`



## 0.7.0 - 2024-11-21

### Added

- Now `FlowVI.ks_test` support for test `K` times and use `M` observed data points in each test.
- Add `RegressorBase.ks_test`.
- Add `RegressorLogLinearStudentTML` that use Student's t distribution to model intrinsic scatter.
- `get_xyw_trans` support 
  - `use_qmc`: use QMC to calculate integral.
  - `ignore_y_err_c_y`: if True, calculate `P(x_obs, y_obs, x_err|theta, y_err)` but not `P(x_obs, y_obs, x_err, y_err|theta)`.

## Changed

- `RegressorBase.sample` default `N=1000` to `N=10000`.
- `get_p_flow` support calculate in batch to avoid OOM.

## 0.6.0 - 2024-11-12

### Added
- The scratch of quantile transformation
- Save loss when save `FlowVI`
- Add `get_cov` for `RegressorML` to measure the covariance matrix by using the Hessian as a Gaussian approximation
- Add `get_posterior_qmc` for `RegressorML` to generate the posterior by quasi monte carlo method

### Changed

- `RegressorML.fit` return best-fitted parameters, corresponding uncertainties, and covariance matrix.

## 0.5.0 - 2024-11-07

### Added
- Support force save for `FlowVI`
- Make `Transfer` can be combined
- `post_shift` method for `FlowVI`

### Changed

- Refactor `raddest.transfer`, e.g. `log_rotation` → `LogRotation`
- Set `N=10000` as default for `raddest.api.fitter.ks_test` 

### Fixed

- fix the bug when try to save `FlowVI` with `flow=None` 

## 0.4.1 - 2024-11-06

### Changed

- Rename the package to `raddest`

## 0.4.0 - 2024-11-05

### Changed

- Rename the package to `garden`

## 0.3.0 - 2024-11-01

### Added

- `RegressorLinearML`, `RegressorLinearKS`, and corresponding example.
- Add `utils` in example to make it more clean.
- Add `self.log_likelihood`, `self.log_posterior` methods for `RegressorML`.
- Use `corner` in example to showcase the posterior.


## 0.2.0 - 2024-10-31

### Added

- Recommend to use `python==3.9`, the development version of `rarden`.
- Add gitee mirror for `ndtest`.
- Require `python>=3.9`, due to the requirement of `optax` 
  - https://github.com/google-deepmind/optax/issues/711
- install `matplotlib` and `ipykernel` when create environment in README. 
  - These two packages are required for running the examples. If `matplotlib` is installed at the end (by conda), it may lead to the conflict of the version of `numpy` and `numpy-base`.
- Acknowledge in README
- Add `pyproject.toml`
- Support apply KDE in batch in `RegressorML.fit()` and `get_xyw_trans` to avoid OOM.

### Changed

- Link the installation of `ndtest` to its own README.
- Add `get_xyw_trans` in `map.py` for general correlation. 

## 0.1.0 - 2024-10-28

### Added

- The First Working Version