# Changelog

## 2026-12-08

### Added

- SKILL.md "Models beyond the shipped ones": documents `n_eps` for multi-stream jax scatter hooks (`eps` of shape `(n_eps, N)`).

### Changed

- Method guide §3: updated search count defaults — `n_grid_refine` defaults to `2 * n_grid`, `n_points` defaults to the power of two closest to `10 ** n_par`, and `n_points_refine` defaults to `2 ** n_par * n_points` (closest power of two to `20 ** n_par` at default `n_points`).
- Method guide §1: removed the overstatement "which more training does not cure" from the overfitting guidance.
- Method guide §3–§5: `fit` and `confidence_set` take a unified `box` for both `method='grid'` (`n_grid_init`/`n_grid`/`n_grid_refine`) and `method='qmc'` (`n_points_init`/`n_points`/`n_points_refine`), with `check='raise'|'warn'|'skip'` for cross-method counts.
- SKILL.md: `RegressorGrid` is renamed to `RegressorSearch` (and "grid regressor" / "KS grid" / "Energy grid" to "search").
- SKILL.md step 5 and method guide §1 / §6: the goodness-of-fit reading rule is stated once — a small `energy_test` p-value is a misfit when `overfit` is False and overfitting when it is True, and a good flow is neither; the sentences that read a small p-value as a misfit, or set the flag apart as "not a verdict", are removed.

- `PiecewiseLogLinearStudentTML` is implemented: Hard Rule 2 (never instantiate it) is removed, the decision table and the method guide (§2) list it with its parameter layout.

## 2026-12-07

### Added

- SKILL.md "Models beyond the shipped ones": the shipped model classes are conveniences; any parametric generator is fitted by subclassing the strategy class (`RegressorML`, `RegressorKS` / `RegressorEnergyPT`, `RegressorEnergyGrad`, or `RegressorGrid` with its own compare constructor), and a shipped model is not to be fitted as a lossy approximation of the model the science asks for.
- Method guide §3 and §4: `fit(..., params_list=[(low, high), ...], method='qmc', n_points=N)` searches a quasi-random point set of each round's box instead of a grid, for models with many parameters; `method` names the search explicitly.
- Method guide §1: `raddest.plotting.plot_variance_check(v_obs, v_err)` draws the precheck's variance condition.

### Changed

- Method guide §5: `LogLinearEnergyGrad` keeps `sig` non-negative (`RegressorEnergyGrad.lower_bounds` declares a parameter's bound on a gradient model); `covariance` describes an interior optimum.

### Removed

- Hard Rule 1 and workflow step 1 (verify the raddest import, never guess an environment) and the `meta.yaml` note that described them: the skill covers the package's use, not the session's environment.

## 2026-12-03 (late)

### Added

- Method guide §1 and SKILL.md workflow step 3: `FlowVI.fit` prechecks the data by default (`precheck=True`, `precheck_action='warn'`); a `variance_too_small` finding means the errors are larger than the scatter of the values they should explain and no flow will pass its check — fix the data, not the training.
- Method guide §3: the KS grid's early stop (`early_stop`, `stop_sigma`, `stop_patience`); the KS statistic's invariance to per-axis rescaling and its weakness against scatter changes; pointer to `docs/ks_usage.md`.

### Changed

- Method guide §6 and SKILL.md step 6: `ks_test` / `energy_test` are stated to be the package's goodness-of-fit tests (no separate method).

## 2026-12-03

### Added

- Method guide and Hard Rule 6: `ks_test(..., permutations=200)` — the exact permutation p-value of the KS statistic on the regressors and on `FlowVI` (the default stays `ndtest`'s analytic approximation, a ranking); `raddest.reg.constructor.ks2d2s_permutation_jax` is the single-pair test on the jax device.

### Changed

- Method guide: the KS grid regressors take `backend="jax"` for `fit` and `confidence_set` (a few milliseconds per grid point); the confidence sets of both grid families are documented in `docs/test_inversion.md`, which the guide points to; the flow-check before reading a set.

## 2026-12-02

### Added

- Method guide: `LogLinearKS(...).confidence_set(x_obs, y_obs, params_list, alpha=0.05, permutations=200)` — the KS family's confidence set by test inversion, exact through the permutation p-value of the KS statistic (the analytic p-value that weights the grid is not a calibrated test: median 0.27 to 0.36 at the true parameters); `ks_test`'s p-value carries the same caveat and `raddest.reg.constructor.ks2d2s_permutation` is the exact alternative.
- Method guide: `BootstrapResult.mean` / `.mean_std` carry the design-averaged estimate of a pairs bootstrap (the replicate mean) and its standard error against the truth; None for the parametric bootstrap.

### Changed

- Method guide: the theory document it points to is `docs/energy_theory.md` (renamed from `docs/theory.md`; the usage guide is `docs/energy_usage.md`) — both cover the energy-distance machinery only.
- Method guide: `SandwichCovariance.at_n_seeds(K)` gives the sandwich of a fit at any `n_seeds` from one evaluation (data part unchanged, simulation part over `K`), so the uncertainty of a planned `n_seeds` is known before the fit is paid for.
- Method guide: when the simulation part dominates the sandwich of a gradient fit, the mean of the pairs-bootstrap replicates is the point estimate to report — it averages the designs at no extra cost (standard error: the sandwich's data part and the replicate std over `sqrt(B)`, in quadrature); `n_seeds` averages the designs inside one fit at `n_seeds`-fold cost per step.

## 2026-11-30

### Added

- Method guide: the energy grid regressors weight the grid by the three-moment law of the closed-form null by default (`weight='three_moment'`; `'quadratic'` is the exact law, `'rank_one'` the cheapest, `'permutation'` the floored permutation p-value) — the floor paragraph of the energy-grid section is rewritten around it; `energy_null(law=...)` replaces `spectrum=True`.
- Method guide: `batch_size` on the jax energy grid backend for devices too small for the whole pooled distance matrix (same p-values, about 1.5x the time); not with `weight='quadratic'`.
- Method guide: `fit` records what it did as `fit_record_`; `covariance(x_obs, y_obs, last_fit=True)` and `bootstrap(x_obs, y_obs, last_fit=True)` take the fitted estimator's design from it, and with explicit arguments both check them against the record (`check='warn'` / `'raise'` / `'skip'`); `get_cov` on the ML regressors does the same for its integration design.

### Changed

- Hard Rule 5 and the method guide: every regressor takes its `seed` at construction (`RegressorBase`), not only the gradient fitter — it is the default of `fit`, `covariance`, `bootstrap`, `confidence_set`, the ML integration design, and of `sample`/`ks_test`/`energy_test`; a regressor built without one draws a seed at construction and records it as `seed`; `fit` and `confidence_set` of the grid regressors take no seed; `fit_seed_`/`bootstrap_seed_` are gone. The ML recipe constructs with `seed=0` and no longer passes seeds per call.

## 2026-11-29

### Changed

- Hard Rule 5 and the method guide: `LogLinearEnergyGrad` takes its `seed` at construction — one seed authority for `fit`, `covariance` and `bootstrap`, which take none; `covariance` evaluates on the fitting design through it. `covariance` and `bootstrap` take `scale` explicitly (default: no scaling) and no longer reuse the fit's; `fit_scale_` is the value to pass back.

## 2026-11-28

### Changed

- Hard Rule 5: pass `seed=` whenever a result must be reproducible — every random entry point of raddest now defaults to `seed=None` (fresh randomness); the method guide's flow preamble passes a fixed seed, and the ML section says which calls must share one.
- Method guide: `weight="law"` on the energy grid regressors — the rank-one law's closed-form p-value (`energy_null`) weights the grid with no permutation floor; exact for a ridge-like sample, for guidance not for a test (`confidence_set` refuses it); the floor paragraph names it as the way out when the whole grid sits at the floor.
- Method guide: `scale="unit_variance"` is the preset of every energy test (computed by the test on the pooled sample; also `scale=` at construction of the energy grid regressors); the energy-gradient section describes `fit(seed=)` as optional (fresh by default, the effective seed recorded as `fit_seed_`), `covariance` as reusing it (the sandwich is evaluated on the fitting design), and the uncertainty recipes; `permutation_resolution` is named for the p-value floor and the overfit-flag requirement; the scale paragraph of the evaluation section.
- Method guide formatting: one paragraph on one line.

## 2026-10-28

### Added

- Initial skill: role, hard rules, data requirements, method decision table (ML likelihood / KS grid / energy grid / energy gradient), and workflow for raddest regression.
- `references/method-guide.md` with worked recipes per family (flow preamble, fit calls, evaluation, ranges).
