# The regressor hierarchy

`raddest.api.fitter` organizes regressors along two axes: the **fit strategy** (how parameters are chosen) and the **model family** (which parameterization of x → y). One class hierarchy carries both, so reading it by axis keeps the picture small.

```mermaid
classDiagram
    class RegressorBase {
        holds xflow / yflow
        seed: int, drawn at construction
        +sample(params, N, ...)
        +ks_test(params, x_obs, y_obs, ...)
        +energy_test(params, x_obs, y_obs, ...)
    }
    class RegressorML {
        maximum likelihood
        gradient trainer on ext-data
        +fit(..., params_0, ...)
        +get_posterior_qmc / mcmc
    }
    class RegressorGrid {
        zoom-in search, a grid or a point set,
        weighted by two-sample compare p-values
        compare_constructor = None
    }
    class RegressorKS {
        binds construct_ks_compare
        2D two-sample KS test
    }
    class RegressorEnergyPT {
        permutation energy test
        numpy / jax grid backends
    }
    class RegressorEnergyGrad {
        gradient descent on the
        energy distance
    }
    class _PositiveSigmaGridMixin {
        sigma axis stays positive
        in regenerated boxes
    }

    RegressorBase <|-- RegressorML
    RegressorBase <|-- RegressorGrid
    RegressorBase <|-- RegressorEnergyGrad
    RegressorGrid <|-- RegressorKS
    RegressorGrid <|-- RegressorEnergyPT
    RegressorKS <|-- LogLinearKS
    RegressorKS <|-- LinearKS
    RegressorEnergyPT <|-- LogLinearEnergyPT
    RegressorML <|-- LogLinearML
    RegressorML <|-- SaturatedLogLinearML
    RegressorML <|-- PiecewiseLogLinearML
    RegressorML <|-- PiecewiseLogLinearStudentTML
    RegressorML <|-- LogLinearStudentTML
    RegressorML <|-- LinearML
    RegressorEnergyGrad <|-- LogLinearEnergyGrad
    _PositiveSigmaGridMixin <|-- LogLinearKS
    _PositiveSigmaGridMixin <|-- LinearKS
    _PositiveSigmaGridMixin <|-- LogLinearEnergyPT
```

Every regressor carries one `seed`, a constructor argument of `RegressorBase` that is drawn fresh when omitted and recorded as `seed`. It is the default of every random draw the object makes — the fit's synthetic side, the sandwich, the bootstrap, the confidence set, the ML integration design, and the `sample`/`ks_test`/`energy_test` tools — so a regressor repeats itself, `fit` and `confidence_set` take no seed, and `type(reg)(..., seed=reg.seed)` rebuilds a regressor's randomness.

## The strategy axis

- **`RegressorML`** — maximum likelihood: the flows are integrated into (x_ext, y_ext, w) points and weights, and a jit-compiled gradient trainer maximizes the weighted log-likelihood. Posterior access via QMC or MCMC on the same machinery.
- **`RegressorGrid`** — distribution-test zoom-in search: each parameter point — of a grid, `method='grid'` (the default), or of a quasi-random point set, `method='qmc'` ([ks_usage.md](ks_usage.md)) — generates a synthetic 2D sample, a two-sample statistic scores it against the observed sample, and the p-value weights the next round. The statistic is a bound `compare_constructor`; the base class binds none and `fit` raises without one.
  - **`RegressorKS`** — the KS binding: `construct_ks_compare` (`ndtest.ksnd.ks2d2s`).
  - **`RegressorEnergyPT`** — the energy binding: the permutation energy-distance test, with a `numpy` backend (one joblib worker per grid point) and a `jax` backend (the whole grid as batched matrix products on the GPU). `LogLinearEnergyPT` runs either; cross-backend parity is pinned by `test/reg/test_energy.py` and `test/api/fitter/test_grid.py`.
- **`RegressorEnergyGrad`** — no grid: the synthetic sample is generated differentiably from the parameters and the energy distance to the observed sample is minimized directly.

## The model axis

`LogLinear*` (y = 10^(k log10 x + b + sig ε)), `SaturatedLogLinear*` (sigmoid-blended exponential tails), `PiecewiseLogLinear*` (segmented with optional equality constraints via `A_eq`/`b_eq`), `*StudentTML` (student-t scatter), and `Linear*` (y = k x + b + sig ε). Each model class picks its scatter function and the strategy superclass; `_PositiveSigmaGridMixin` keeps the sigma axis positive for the search-based families.

`PiecewiseLogLinearStudentTML` is currently not instantiable — it references a step factory that does not exist; see `TODO.md` for the pending implement-or-remove decision.

## Where the pieces live

- `raddest.api.fitter` — the classes above, as a package layered by role: `base.py` (`RegressorBase` with the shared result records and design checks), `ml.py` / `grid.py` / `grad.py` (the three fit strategies), and `models.py` (the concrete regressors that bind a model family to a strategy). Every class is imported from `raddest.api.fitter` itself.
- `raddest.reg.mock` — scatter families, conditional generators, flow-pair mock draws (statistic-agnostic, shared by all strategies); the `(k, b, sig)` parser/printer helpers live with the search machinery in `raddest.search` (`grid_search`, `qmc_search`, `zoom_in_search` and the box generators).
- `raddest.reg.constructor` also carries the KS compare of the grid (`construct_ks_compare`, `construct_ks_compare_jax`, `ks2d2s_permutation(_jax)`); `raddest.reg.energy` — the energy distance/test and its compare/loss constructors.
- `raddest.reg.constructor` — likelihood/step/generator factories; `raddest.reg.map` — the (obs, err) grid integration; `raddest.reg.func(_jax)` — the model functions and their jax twins.
