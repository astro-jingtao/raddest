# Changelog

## 2026-11-28

### Changed

- Hard Rule 5: pass `seed=` whenever a result must be reproducible — every random entry point of raddest now defaults to `seed=None` (fresh randomness); the method guide's flow preamble passes a fixed seed, and the ML section says which calls must share one.
- Method guide: `scale="unit_variance"` is the preset of every energy test (computed by the test on the pooled sample; also `scale=` at construction of the energy grid regressors); the energy-gradient section describes `fit(seed=)` as optional (fresh by default, the effective seed recorded as `fit_seed_`), `covariance` as reusing it (the sandwich is evaluated on the fitting design), and the uncertainty recipes; `permutation_resolution` is named for the p-value floor and the overfit-flag requirement; the scale paragraph of the evaluation section.
- Method guide formatting: one paragraph on one line.

## 2026-10-28

### Added

- Initial skill: role, hard rules, data requirements, method decision table (ML likelihood / KS grid / energy grid / energy gradient), and workflow for raddest regression.
- `references/method-guide.md` with worked recipes per family (flow preamble, fit calls, evaluation, ranges).
