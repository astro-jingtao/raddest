# TODO

Deferred work: planned features and naming decisions. The 2026-10-29 lint campaign's last two findings — the unimplemented `PiecewiseLogLinearStudentTML` step factory and the `MyPchipInterpolator` inverse — were implemented on 2026-12-08; `ruff check .` reports 0 findings with no waiver.

## Planned features

### Auto-tuning of the flow training

`FlowVI.fit` takes its training knobs (`n_pre`, `n_train`, `n_node`, and the learning rate through `optimizer`) as fixed arguments. On some samples the default training fails the generator-level goodness of fit where another setting of the knobs passes. Two layers are planned, in this order:

- **Preset ladder** (the default route; no new dependency). A short list of presets — default, short, deep, wide, deep-and-wide — ordered by training cost; `fit` trains them in turn and keeps the first that is neither underfitted nor overfitted, a good flow being both: `FlowVI.ks_test(permutations=200)` does not reject, and `FlowVI.energy_test(scale='unit_variance')` (two-tailed, its default) does not reject in either direction — a small p-value with `overfit=False` is underfitting, with `overfit=True` overfitting — on at least two flow seeds and three synthetic draws, the smallest p-values of them all. The training loss cannot be the gate: on a heavy-tail mock of 300 points the preset with the lowest loss comes out closest to its own data — the two-tailed energy test flags it as overfitted — while the default passes at a higher loss. Overfitting is a capacity the sample size does not support (at 300 points a spline network of hidden width 16 passes where the default width of 128 is flagged), so the ladder's presets vary capacity as well as length.
- **Capacity against sample size** (the ladder's missing measurement). How much capacity a sample of `n` points supports is unmeasured: width 16 is not flagged at 300 points and has not been tested at 3000, where it may underfit. About half a day of fits on the general sample set; until then the ladder's capacity presets carry no ordering by `n`.
- **optuna search** (an optional extra `raddest[tune]`, imported only when used). The fallback when the ladder's best preset narrowly fails: a TPE search over the same knobs, with a held-out objective averaged over flow seeds — the energy distance or the log-likelihood on points left out of the training, since the distance to the training data itself rewards a flow that copies them; continuous, without the floor of a p-value — about 20 trials under a time budget; 15 to 40 minutes per flow at `n = 10^4`. optuna 5.0 adds seven packages to the environment, among them its storage layer (alembic, SQLAlchemy, Mako), which is unused here.

Both layers wait for a more general sample set: the pass/fail pattern of the presets measured on the current mock samples does not carry over to real data, so a preset list or a gate threshold chosen from them would encode the wrong ranking. The sample set comes first; the ladder, then the search, follow.

### Row-batched ML evaluation and default flow batching

`RegressorML.fit`, `RegressorML.get_cov`, and the posterior helpers (`log_likelihood`, `log_posterior`, `get_posterior_qmc`, `get_posterior_mcmc`) pass the entire integration design `(N, n_node^2)` into one likelihood, gradient, or Hessian call, and `RegressorML.get_ext_data` defaults `flow_batch_size` to `None` (evaluating all `N * n_node^2` nodes through each flow at once). For custom `p_cond` families whose conditional density carries an inner quadrature or large intermediate tensors, whole-design Hessian and flow passes exceed 32 GB device memory at a few thousand observed points. Add an optional `batch_size` (in design rows) to `RegressorML` so the mean log-likelihood, its gradient, its Hessian, and the posterior evaluations accumulate row-count-weighted batch means — matching whole-design values up to floating-point summation order — and set a sensible finite default for `flow_batch_size` in `get_ext_data`.

### Packaging: `ndtest` in `install_requires`

`raddest.api.fitter.base`, `raddest.api.flowvi`, `raddest.api.post_processor`, `raddest.reg.constructor`, `raddest.shrink`, and `raddest.x_xerr` import `ndtest` unconditionally, while `setup.py`'s `install_requires` omits it because `ndtest` is currently a git dependency rather than a PyPI release (the README instructs installing it separately). Once `ndtest` (>= 0.4.0) is published to PyPI, add `ndtest>=0.4.0` to `install_requires` (or defer the import with an actionable error message if a non-PyPI distribution stays permanent).

## Structural campaigns (bulk work, schedule explicitly)

- (none — the annotation, docstring, and wide-signature campaigns were completed on 2026-10-29; PLR0917 was resolved by keyword-only conversions, and PLR0913 was deselected outright on 2026-11-24 with its 27 waivers removed.)

## Naming decisions (pending)

Names that no longer match what the thing is; none is executed yet — each needs a rename decision (including hard-rename vs deprecated-alias policy) before the next release.

- ~~`RegressorKS` (`raddest/api/fitter.py`): despite the name it is the general distribution-distance grid-search regressor — the comparison statistic is decided by `compare_constructor`~~ — done: `RegressorGrid` (`raddest/api/fitter/grid.py`) is the statistic-agnostic zoom-in strategy and `RegressorKS` binds the KS compare; the entry stayed listed after the split landed.
- ~~`raddest/api/post_processer.py`: misspelling of `post_processor`~~ — done 2026-11-25: renamed to `raddest.api.post_processor`, test file renamed with it.
- ~~`raddest/reg/ks.py`: module name binds to KS but hosts statistic-agnostic machinery~~ — done 2026-11-25: the scatter/generation machinery moved to `raddest.reg.mock` and the parser/print helpers to `raddest.search`; `ks.py` kept only the KS comparators, which are removed since (the KS compare of the grid is `construct_ks_compare` in `raddest.reg.constructor`).
- ~~`RegressorGrid` and `_PositiveSigmaGridMixin` (`raddest/api/fitter/grid.py`): since 2026-12-08 the strategy searches a grid or a quasi-random point set (`method='qmc'`), so "grid" names only the default~~ — done: renamed to `RegressorSearch` and `_PositiveSigmaSearchMixin` in `raddest/api/fitter/search.py` (with `_prepare_search_compare` and the batch compare helpers renamed alongside).
- Checked and found accurate: `ks_test` / `energy_test` methods (each is the named statistic), `RegressorEnergyPT` / `LogLinearEnergyPT` (permutation test), `RegressorEnergyGrad`, the `RegressorML` family (maximum likelihood), `_PositiveSigmaSearchMixin`, `FlowVI`, the `Transfer` subclasses. `GaussHermiteQuadrature.py` uses a CamelCase filename (PEP 8 wants lowercase) — cosmetic; fold into any rename round.
