# TODO

Deferred `ruff` findings (config: `ruff.toml`, introduced with the ruff setup). The 2026-10-29 lint campaign resolved all 1425 findings from the original triage except the dead-code pair below (user decision: defer the implement-or-remove choice). The ruff-visible half is suppressed since 2026-11-25 with a reasoned `# noqa: F821` at the site (user decision: silence is acceptable for this one known site so that `ruff check` — a required CI gate since then — passes); the pair itself stays here until it is implemented or removed. `ruff check .` currently reports 0 findings.

## Bugs (fix first)

- `raddest/api/fitter/models.py` — `PiecewiseLogLinearStudentTML.__init__` references `piecewise_linear_studentT_step_factory`, which does not exist anywhere in the codebase; instantiating the class raises `NameError`. The class is marked `# TODO: to implement`; the undefined name carries a reasoned `# noqa: F821` (see header). Either implement the student-T piecewise step factory or remove the class until it exists — the noqa goes with whichever outcome. Its method bodies are excluded from coverage for exactly this reason.
- `raddest/interpolator.py` — `MyPchipInterpolator.__init__` calls `get_inverse_coefficients_breakpoints`, which does not exist anywhere; the class cannot be instantiated, so `transform`/`inverse_transform`/`diff`/`from_params` are unreachable (ruff-invisible because the call goes through `self.`, so no noqa applies). Either implement the inverse-coefficients construction (nontrivial for a PPoly) or drop the module; its bodies are excluded from coverage for this reason.

## Planned features

### Auto-tuning of the flow training

`FlowVI.fit` takes its training knobs (`n_pre`, `n_train`, `n_node`, and the learning rate through `optimizer`) as fixed arguments. On some samples the default training fails the generator-level goodness of fit where another setting of the knobs passes. Two layers are planned, in this order:

- **Preset ladder** (the default route; no new dependency). A short list of presets — default, short, deep, wide, deep-and-wide — ordered by training cost; `fit` trains them in turn and keeps the first that passes a generator-level gate: `FlowVI.ks_test` and `FlowVI.energy_test(scale='unit_variance')`, on at least two flow seeds and three synthetic draws, the smallest p-value of them all. The training loss cannot be the gate: on a heavy-tail mock the preset with the lowest loss fails the energy gate while the default passes it at a higher loss. When no preset passes, `fit` reports the whole table and stops — a model-class limit (a sharp edge of `x_err | x` that a smooth flow does not represent) is not tuned away.
- **optuna search** (an optional extra `raddest[tune]`, imported only when used). The fallback when the ladder's best preset narrowly fails: a TPE search over the same knobs, with the multi-seed mean energy distance as the objective (continuous, without the floor of a p-value), about 20 trials under a time budget; 15 to 40 minutes per flow at `n = 10^4`. optuna 5.0 adds seven packages to the environment, among them its storage layer (alembic, SQLAlchemy, Mako), which is unused here.

Both layers wait for a more general sample set: the pass/fail pattern of the presets measured on the current mock samples does not carry over to real data, so a preset list or a gate threshold chosen from them would encode the wrong ranking. The sample set comes first; the ladder, then the search, follow.

## Structural campaigns (bulk work, schedule explicitly)

- (none — the annotation, docstring, and wide-signature campaigns were completed on 2026-10-29; PLR0917 was resolved by keyword-only conversions, and PLR0913 was deselected outright on 2026-11-24 with its 27 waivers removed.)

## Naming decisions (pending)

Names that no longer match what the thing is; none is executed yet — each needs a rename decision (including hard-rename vs deprecated-alias policy) before the next release.

- ~~`RegressorKS` (`raddest/api/fitter.py`): despite the name it is the general distribution-distance grid-search regressor — the comparison statistic is decided by `compare_constructor`~~ — done: `RegressorGrid` (`raddest/api/fitter/grid.py`) is the statistic-agnostic zoom-in strategy and `RegressorKS` binds the KS compare; the entry stayed listed after the split landed.
- ~~`raddest/api/post_processer.py`: misspelling of `post_processor`~~ — done 2026-11-25: renamed to `raddest.api.post_processor`, test file renamed with it.
- ~~`raddest/reg/ks.py`: module name binds to KS but hosts statistic-agnostic machinery~~ — done 2026-11-25: the scatter/generation machinery moved to `raddest.reg.mock` and the parser/print helpers to `raddest.grid_search`; `ks.py` kept only the KS comparators, which are removed since (the KS compare of the grid is `construct_ks_compare` in `raddest.reg.constructor`).
- Checked and found accurate: `ks_test` / `energy_test` methods (each is the named statistic), `RegressorEnergyPT` / `LogLinearEnergyPT` (permutation test), `RegressorEnergyGrad`, the `RegressorML` family (maximum likelihood), `_PositiveSigmaGridMixin`, `FlowVI`, the `Transfer` subclasses. `GaussHermiteQuadrature.py` uses a CamelCase filename (PEP 8 wants lowercase) — cosmetic; fold into any rename round.
