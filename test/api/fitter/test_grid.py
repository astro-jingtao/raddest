from conftest import TRUE_PARAMS
import numpy as np
import pytest

from raddest.api.fitter import (
    LinearKS,
    LogLinearEnergyPT,
    LogLinearKS,
    RegressorEnergyPT,
    RegressorGrid,
    RegressorKS,
)
from raddest.grid_search import parser_anylinear, print_mean_std_loglinear
from raddest.reg import energy
from raddest.reg.constructor import construct_generator_cond, construct_ks_compare
from raddest.reg.mock import loglinear_scatter


class TestRegressorGridInit:
    def test_func_none_raises(self, session_flows):
        xflow, yflow = session_flows
        with pytest.raises(ValueError, match="No function"):
            RegressorGrid(
                xflow, yflow, None, parser=lambda r, i: r, print_mean_std=lambda a, b: None
            )

    def test_quantile_gen_new_grid(self, session_flows, obs_data):
        xflow, yflow = session_flows
        regressor = RegressorGrid(
            xflow,
            yflow,
            lambda x, params: params[0] * x + params[1],
            parser=lambda res, iargs: np.zeros((len(res), 5)),
            print_mean_std=lambda a, b: None,
            gen_new_grid="quantile",
        )
        assert regressor.gen_new_grid_name == "quantile"

        _x_obs, _, _y_obs, _ = obs_data
        np.random.seed(0)
        res = regressor.gen_new_grid(
            np.column_stack(
                [
                    np.linspace(1, 3, 9),
                    np.linspace(0, 1, 9),
                    np.linspace(0.05, 0.2, 9),
                    np.linspace(0, 1, 9),
                    np.linspace(0, 1, 9),
                ]
            ),
            n_par=3,
            w_index=4,
        )
        assert len(res) == 3

    def test_custom_gen_new_grid(self, session_flows):
        def custom_grid(res_arr, *, n_par, w_index, **kwargs):
            return [np.linspace(0, 1, 3) for _ in range(n_par)]

        xflow, yflow = session_flows
        regressor = RegressorGrid(
            xflow,
            yflow,
            lambda x, params: params[0] * x + params[1],
            parser=lambda res, iargs: np.zeros((len(res), 5)),
            print_mean_std=lambda a, b: None,
            gen_new_grid=custom_grid,
        )
        assert regressor.gen_new_grid_name == "custom"

    def test_gen_new_grid_of_another_type_raises(self, session_flows):
        # neither a known name nor a callable: refused at construction, not
        # as a missing attribute at the first fit
        xflow, yflow = session_flows
        with pytest.raises(TypeError, match="gen_new_grid must be"):
            RegressorGrid(
                xflow,
                yflow,
                lambda x, params: params[0] * x + params[1],
                parser=lambda res, iargs: np.zeros((len(res), 5)),
                print_mean_std=lambda a, b: None,
                gen_new_grid=5,
            )


class TestRegressorGridLayering:
    """The grid machinery is statistic-agnostic; KS is one binding of it."""

    def test_base_binds_no_compare_and_fit_raises(self, session_flows):
        xflow, yflow = session_flows
        regressor = RegressorGrid(
            xflow,
            yflow,
            lambda x, params: params[0] * x + params[1],
            parser=lambda res, iargs: res,
            print_mean_std=lambda a, b: None,
        )
        assert regressor.compare_constructor is None
        with pytest.raises(ValueError, match="binds no compare_constructor"):
            regressor.fit(None, None, params_list=[[1.0]], N=10)

    def test_ks_layer_binds_the_ks_compare(self, session_flows):
        xflow, yflow = session_flows
        regressor = RegressorKS(
            xflow,
            yflow,
            lambda x, params: params[0] * x + params[1],
            parser=lambda res, iargs: res,
            print_mean_std=lambda a, b: None,
        )
        assert regressor.compare_constructor is construct_ks_compare

    def test_the_jax_backend_needs_its_batch_compare(self):
        # a numpy-built regressor binds no jax batch compare: claiming the
        # jax backend is refused before anything is evaluated
        regressor = RegressorKS(
            None,
            None,
            lambda x, params: x,
            parser=lambda res, iargs: res,
            print_mean_std=lambda a, b: None,
        )
        assert regressor.compare_batch_constructor is None
        regressor.backend = "jax"
        with pytest.raises(ValueError, match="defines no jax grid backend"):
            regressor.fit(None, None, params_list=[[1.0]], N=10)

    def test_energy_regressor_is_grid_not_ks(self):
        assert issubclass(RegressorEnergyPT, RegressorGrid)
        assert not issubclass(RegressorEnergyPT, RegressorKS)


class TestEnergyPTHierarchy:
    """Model and fitting strategy are separate inheritance axes."""

    def test_loglinear_energy_pt_is_not_a_loglinear_ks(self):
        # no flows needed: the class hierarchy is inspectable without fitting
        regressor_pt = LogLinearEnergyPT(None, None)
        assert isinstance(regressor_pt, RegressorEnergyPT)
        assert isinstance(regressor_pt, RegressorGrid)
        assert not isinstance(regressor_pt, LogLinearKS)

    def test_sigma_grid_defaults_shared_with_ks_models(self):
        pt = LogLinearEnergyPT(None, None)
        ks = LogLinearKS(None, None)
        linear = LinearKS(None, None)
        for reg in (pt, ks, linear):
            assert reg._set_gen_new_grid_kwargs({})["range_par"][2] == [0, np.inf]
            assert reg._set_gen_new_grid_refine_kwargs({})["range_par"][2] == [0, np.inf]

    def test_jax_backend_requires_func_x2y_jax(self):
        class NoJaxPT(RegressorEnergyPT):
            def __init__(self) -> None:
                RegressorEnergyPT.__init__(
                    self,
                    None,
                    None,
                    lambda x, p: x,
                    parser=lambda res, iargs: res,
                    print_mean_std=lambda m, s: None,
                    backend="jax",
                )

        with pytest.raises(ValueError, match="func_x2y_jax"):
            NoJaxPT().fit(None, None, params_list=[[1.0]], N=10)


@pytest.mark.slow
class TestBackendFitParity:
    """The numpy and jax grid backends produce the same fit on shared inputs.

    Both fits run on the same flows, observed data, and synthetic-side inputs
    (both regressors carry ``seed=0``, which fixes the x draw and the y
    error-matching table), and clip the synthetic y to the same configured y
    range; the
    backends draw their per-grid-point noise and permutation streams
    independently (the jax backend shares its permutation masks across the
    grid), so parity holds to the fit-to-fit Monte-Carlo noise, not bitwise.

    Calibrated on this fixture's data (pzflow 3.1.3 stack, six noise seeds
    per engine, shared synthetic-side inputs): stat-column correlation
    numpy-vs-jax 0.9981-0.9984 (seed 0, used here: 0.9981) against the
    engines' own spread 0.9980-0.9984 (numpy-vs-numpy) and 0.9979-0.9985
    (jax-vs-jax); mean-statistic relative difference 0.03-0.28% (seed 0:
    0.16%) against 0.02-0.33% and 0.01-0.45%; params_mean / params_std
    agreement within [0.011, 0.004, 0.003] / [0.011, 0.011, 0.002] against
    [0.008, 0.005, 0.002] / [0.009, 0.011, 0.002] and [0.019, 0.006, 0.002] /
    [0.008, 0.013, 0.002]. Every threshold sits about twice outside the wider
    engine's spread. The inconsistent clip bounds this test guards against
    (the numpy path clipping to the y_kdt draw's range instead of the
    configured one) move the mean statistic by 17-21% on a well-fitted flow.
    """

    def test_jax_backend_fit_matches_numpy_backend_fit(self, fitted_regressors):
        regressor_pt, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors
        params_list = [
            np.linspace(1.6, 2.4, 2),
            np.linspace(0.1, 0.9, 2),
            np.linspace(0.05, 0.15, 2),
        ]

        np.random.seed(7)
        mean_np, std_np, res_np = regressor_pt.fit(
            x_obs,
            y_obs,
            params_list=params_list,
            N=300,
            num_process=2,
            max_i=1,
            refine=False,
        )
        mean_jax, std_jax, res_jax = regressor_pt_jax.fit(
            x_obs,
            y_obs,
            params_list=params_list,
            N=300,
            num_process=1,
            max_i=1,
            refine=False,
        )

        # same grid points in the same order
        assert res_np.shape == res_jax.shape
        np.testing.assert_allclose(res_np[:, :3], res_jax[:, :3])

        stat_np, stat_jax = res_np[:, 3], res_jax[:, 3]
        assert np.corrcoef(stat_np, stat_jax)[0, 1] > 0.995
        assert abs(stat_jax.mean() - stat_np.mean()) / stat_np.mean() < 0.01
        assert np.all((res_np[:, 4] > 0) & (res_np[:, 4] <= 1))
        assert np.all((res_jax[:, 4] > 0) & (res_jax[:, 4] <= 1))

        assert np.all(np.abs(mean_jax - mean_np) < [0.04, 0.03, 0.01])
        assert np.all(np.abs(std_jax - std_np) < [0.04, 0.03, 0.01])

    @pytest.mark.parametrize("weight", ["permutation", "three_moment"])
    def test_batch_size_reaches_the_jax_compare(self, fitted_regressors, weight):
        regressor_pt, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors
        kw = {"permutations": 30, "backend": "jax", "seed": 0, "weight": weight}
        whole = type(regressor_pt_jax)(regressor_pt_jax.xflow, regressor_pt_jax.yflow, **kw)
        blocked = type(regressor_pt_jax)(
            regressor_pt_jax.xflow, regressor_pt_jax.yflow, batch_size=200, **kw
        )
        ranges = {"x_range": None, "x_err_range": None, "y_range": None, "y_err_range": None}
        batch_whole = whole._prepare_grid_compare(x_obs, y_obs, N=300, **ranges)[1]
        batch_blocked = blocked._prepare_grid_compare(x_obs, y_obs, N=300, **ranges)[1]
        params = np.array([[1.8, 0.3, 0.1], [2.0, 0.5, 0.1], [2.2, 0.7, 0.05]])
        np.testing.assert_allclose(batch_blocked(params), batch_whole(params), rtol=1e-4, atol=1e-6)
        assert blocked.batch_size == 200
        # the exact quadratic form needs the whole matrix: refused at construction
        with pytest.raises(ValueError, match="batch_size"):
            type(regressor_pt_jax)(
                regressor_pt_jax.xflow,
                regressor_pt_jax.yflow,
                weight="quadratic",
                batch_size=200,
                backend="jax",
            )
        # the numpy backend holds the matrix in host memory and just carries it
        reg_np = type(regressor_pt)(
            regressor_pt.xflow, regressor_pt.yflow, weight="permutation", batch_size=200
        )
        assert reg_np.batch_size == 200

    def test_the_constructor_seed_makes_the_numpy_grid_reproducible(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        params_list = [
            np.linspace(1.8, 2.2, 2),
            np.linspace(0.3, 0.7, 2),
            np.linspace(0.05, 0.15, 2),
        ]

        def fit(seed, global_seed):
            np.random.seed(global_seed)
            regressor = LogLinearEnergyPT(
                regressor_pt.xflow, regressor_pt.yflow, permutations=50, seed=seed
            )
            return regressor.fit(
                x_obs,
                y_obs,
                params_list=params_list,
                N=300,
                num_process=1,
                max_i=1,
                refine=False,
            )[2]

        # every column — parameters, statistics, and permutation p-values —
        # is identical for the same seed whatever numpy's global RNG holds
        np.testing.assert_array_equal(fit(5, 3), fit(5, 99))
        assert not np.allclose(fit(5, 3)[:, 4], fit(6, 3)[:, 4])
        # the fit takes no seed: the constructor's is the only entrance
        with pytest.raises(TypeError, match="seed"):
            regressor_pt.fit(x_obs, y_obs, params_list=params_list, N=50, seed=0)

    def test_scale_preset_weights_both_backends(self, fitted_regressors):
        regressor_pt, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors
        params_list = [
            np.linspace(1.8, 2.2, 2),
            np.linspace(0.3, 0.7, 2),
            np.linspace(0.05, 0.15, 2),
        ]
        kw = {"params_list": params_list, "N": 300, "max_i": 1, "refine": False}
        for reg in (regressor_pt, regressor_pt_jax):
            reg_uv = type(reg)(
                reg.xflow,
                reg.yflow,
                permutations=30,
                scale="unit_variance",
                seed=0,
                weight="permutation",
                **({"backend": "jax"} if reg.backend == "jax" else {}),
            )
            # res_arr columns: the three parameters, the statistic, the p-value
            res_raw = reg.fit(x_obs, y_obs, **kw)[2]
            res_uv = reg_uv.fit(x_obs, y_obs, **kw)[2]
            assert np.all(np.isfinite(res_uv))
            assert not np.allclose(res_uv[:, 4], res_raw[:, 4], rtol=1e-3)
        with pytest.raises(ValueError, match="unit_variance"):
            LogLinearEnergyPT(regressor_pt.xflow, regressor_pt.yflow, scale="standardize")

    @pytest.mark.parametrize("law", ["rank_one", "three_moment", "quadratic"])
    def test_law_weight_guides_both_backends_and_is_no_confidence_set(self, fitted_regressors, law):
        regressor_pt, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors
        params_list = [
            np.linspace(1.8, 2.2, 3),
            np.linspace(0.3, 0.7, 3),
            np.linspace(0.05, 0.15, 2),
        ]
        kw = {"params_list": params_list, "N": 300, "max_i": 1, "refine": False}
        for reg in (regressor_pt, regressor_pt_jax):
            reg_law = type(reg)(
                reg.xflow,
                reg.yflow,
                permutations=30,
                weight=law,
                seed=0,
                **({"backend": "jax"} if reg.backend == "jax" else {}),
            )
            # res_arr columns: the three parameters, the statistic, the p-value
            # (a far grid point's p-value underflows to exactly 0)
            res_law = reg_law.fit(x_obs, y_obs, **kw)[2]
            assert np.all(np.isfinite(res_law))
            assert np.all((res_law[:, 4] >= 0) & (res_law[:, 4] <= 1))
            assert res_law[:, 4].max() > 0.1
            # a grid point far from the truth falls below the permutation
            # floor of 30 permutations, which the law resolves
            assert res_law[:, 4].min() < 1 / 31
            with pytest.raises(ValueError, match="confidence_set"):
                reg_law.confidence_set(x_obs, y_obs, params_list, N=100)
        with pytest.raises(ValueError, match="weight"):
            LogLinearEnergyPT(regressor_pt.xflow, regressor_pt.yflow, weight="z")

    def test_the_constructor_seed_reaches_the_ks_compare(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        params_list = [
            np.linspace(1.8, 2.2, 2),
            np.linspace(0.3, 0.7, 2),
            np.linspace(0.05, 0.15, 2),
        ]

        def fit(seed):
            regressor_ks = LogLinearKS(regressor_pt.xflow, regressor_pt.yflow, seed=seed)
            return regressor_ks.fit(
                x_obs,
                y_obs,
                params_list=params_list,
                N=300,
                num_process=1,
                max_i=0,
                refine=False,
            )[2]

        np.testing.assert_array_equal(fit(5), fit(5))
        assert not np.allclose(fit(5)[:, 3], fit(6)[:, 3])

    def test_compare_closures_draw_from_the_seed(self):
        # the closures accept a seed keyword and are deterministic under it
        def scatter(x, params, rng=None):
            eps = (
                rng.standard_normal(x.shape) if rng is not None else np.random.normal(size=x.shape)
            )
            return params[0] * x + params[1] * eps

        generator_cond = construct_generator_cond(scatter)
        x_gen = np.linspace(1, 2, 60)
        x_obs_gen = x_gen
        y_kdt = np.linspace(0, 5, 200)
        y_err_kdt = np.full(200, 0.1)
        x_obs = np.linspace(1, 2, 50)
        y_obs = np.linspace(1, 3, 50)
        energy_compare = energy.construct_energy_compare(
            generator_cond,
            x_gen,
            x_obs_gen,
            y_kdt,
            y_err_kdt,
            x_obs=x_obs,
            y_obs=y_obs,
            permutations=50,
        )
        ks_compare = construct_ks_compare(
            generator_cond,
            x_gen,
            x_obs_gen,
            y_kdt,
            y_err_kdt,
            x_obs=x_obs,
            y_obs=y_obs,
        )
        for compare in (energy_compare, ks_compare):
            a = compare(1.0, 0.1, seed=3)
            np.random.seed(123)
            b = compare(1.0, 0.1, seed=3)
            assert a == b
            assert compare(1.0, 0.1) != compare(1.0, 0.1, seed=3)


@pytest.mark.slow
class TestGridFitClipBounds:
    """``fit`` hands the configured y range to the numpy compare constructor,
    the same bounds ``sample`` and the jax backend clip the synthetic y to."""

    PARAMS_LIST = [
        np.linspace(1.6, 2.4, 2),
        np.linspace(0.1, 0.9, 2),
        np.linspace(0.05, 0.15, 2),
    ]

    @staticmethod
    def _recorded_bounds(regressor, x_obs, y_obs, **fit_kwargs) -> tuple:
        seen = {}

        def recording_constructor(
            generator_cond, x_gen, x_obs_gen, y_kdt, y_err_kdt, *, x_obs, y_obs, y_min, y_max
        ):
            seen["bounds"] = (float(y_min), float(y_max))
            return lambda *params, seed=None: (1.0, 1.0)

        regressor.compare_constructor = recording_constructor
        regressor.fit(
            x_obs,
            y_obs,
            params_list=TestGridFitClipBounds.PARAMS_LIST,
            N=50,
            num_process=1,
            max_i=1,
            refine=False,
            **fit_kwargs,
        )
        return seen["bounds"]

    def test_default_bounds_are_the_y_flow_range(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        regressor = LogLinearEnergyPT(regressor_pt.xflow, regressor_pt.yflow)

        bounds = self._recorded_bounds(regressor, x_obs, y_obs)

        assert bounds == (regressor.yflow.x_min, regressor.yflow.x_max)

    def test_explicit_y_range_is_forwarded(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        regressor = LogLinearEnergyPT(regressor_pt.xflow, regressor_pt.yflow)

        bounds = self._recorded_bounds(regressor, x_obs, y_obs, y_range=(2.0, 30.0))

        assert bounds == (2.0, 30.0)


class TestEnergyPTConfidenceSet:
    PARAMS_LIST = [np.linspace(0.5, 3.5, 5), np.linspace(-0.5, 1.5, 5), np.linspace(0.02, 0.4, 5)]

    def test_set_projections_and_censoring(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        truth = (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"])
        kw = {"alpha": 0.05, "N": 200, "num_process": 2}
        cs = regressor_pt.confidence_set(x_obs, y_obs, self.PARAMS_LIST, **kw)
        assert cs.params.shape == (125, 3)
        assert cs.member.shape == cs.stat.shape == cs.p.shape == (125,)
        assert np.array_equal(cs.member, cs.p > 0.05)
        assert not cs.empty
        assert np.all(cs.lower <= cs.upper)
        for j in range(3):
            assert cs.lower[j] >= self.PARAMS_LIST[j][0]
            assert cs.upper[j] <= self.PARAMS_LIST[j][-1]
            assert cs.lower[j] <= truth[j] <= cs.upper[j]
        # k and b are resolved well inside the grid; the scatter axis has
        # little power here (the raw-scale test looks mostly at x), so the
        # set may run to the lowest sig value — censored there is honest
        assert not cs.censored[:2].any()
        # reproducible under the regressor's seed on the numpy backend
        again = regressor_pt.confidence_set(x_obs, y_obs, self.PARAMS_LIST, **kw)
        np.testing.assert_array_equal(cs.p, again.p)
        # a grid narrower than the set is censored on every axis (the b range
        # 0.4-0.6 sat at the edge of the set on this fixture: a marginal
        # p-value at its ends flipped with the GPU's run-to-run noise)
        narrow = [np.linspace(1.9, 2.1, 3), np.linspace(0.45, 0.55, 3), np.linspace(0.08, 0.12, 3)]
        cs_narrow = regressor_pt.confidence_set(x_obs, y_obs, narrow, N=200, num_process=2)
        assert cs_narrow.censored.all()
        with pytest.raises(ValueError, match="alpha"):
            regressor_pt.confidence_set(x_obs, y_obs, self.PARAMS_LIST, alpha=1.0)
        # the set takes no seed: the constructor's is the only entrance
        with pytest.raises(TypeError, match="seed"):
            regressor_pt.confidence_set(x_obs, y_obs, self.PARAMS_LIST, N=50, seed=0)

    def test_jax_backend(self, fitted_regressors):
        _, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors
        cs = regressor_pt_jax.confidence_set(x_obs, y_obs, self.PARAMS_LIST, N=200)
        assert cs.params.shape == (125, 3)
        assert np.array_equal(cs.member, cs.p > 0.05)
        assert not cs.empty


@pytest.mark.slow
class TestKSConfidenceSet:
    PARAMS_LIST = [np.linspace(0.5, 3.5, 5), np.linspace(-0.5, 1.5, 5), np.linspace(0.02, 0.4, 5)]

    def test_set_projections_and_censoring(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        truth = (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"])
        regressor_ks = LogLinearKS(regressor_pt.xflow, regressor_pt.yflow, seed=0)
        kw = {"alpha": 0.05, "N": 200, "permutations": 50, "num_process": 2}
        cs = regressor_ks.confidence_set(x_obs, y_obs, self.PARAMS_LIST, **kw)
        assert cs.params.shape == (125, 3)
        assert cs.member.shape == cs.stat.shape == cs.p.shape == (125,)
        assert np.array_equal(cs.member, cs.p > 0.05)
        assert not cs.empty
        assert np.all(cs.lower <= cs.upper)
        assert np.all(cs.stat >= 0)
        for j in range(3):
            assert cs.lower[j] >= self.PARAMS_LIST[j][0]
            assert cs.upper[j] <= self.PARAMS_LIST[j][-1]
            assert cs.lower[j] <= truth[j] <= cs.upper[j]
        # the p-values are those of a 50-permutation test: k / 51
        assert np.allclose(cs.p * 51, np.round(cs.p * 51), atol=1e-9)
        assert cs.p.min() >= 1 / 51
        # reproducible under the regressor's seed
        again = regressor_ks.confidence_set(x_obs, y_obs, self.PARAMS_LIST, **kw)
        np.testing.assert_array_equal(cs.p, again.p)
        np.testing.assert_array_equal(cs.stat, again.stat)
        # a grid narrower than the set is censored on every axis
        narrow = [np.linspace(1.9, 2.1, 3), np.linspace(0.45, 0.55, 3), np.linspace(0.08, 0.12, 3)]
        cs_narrow = regressor_ks.confidence_set(
            x_obs, y_obs, narrow, N=200, permutations=50, num_process=2
        )
        assert cs_narrow.censored.all()
        with pytest.raises(ValueError, match="alpha"):
            regressor_ks.confidence_set(x_obs, y_obs, self.PARAMS_LIST, alpha=1.0)
        with pytest.raises(ValueError, match="permutations"):
            regressor_ks.confidence_set(x_obs, y_obs, self.PARAMS_LIST, permutations=0)
        # the set takes no seed: the constructor's is the only entrance
        with pytest.raises(TypeError, match="seed"):
            regressor_ks.confidence_set(x_obs, y_obs, self.PARAMS_LIST, N=50, seed=0)

    def test_the_permutation_count_reaches_every_grid_point(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        regressor_ks = LogLinearKS(regressor_pt.xflow, regressor_pt.yflow, seed=0)
        grid = [np.linspace(1.9, 2.1, 2), np.linspace(0.45, 0.55, 2), np.linspace(0.08, 0.12, 2)]
        cs = regressor_ks.confidence_set(x_obs, y_obs, grid, N=100, permutations=4, num_process=1)
        assert set(np.round(cs.p, 10)) <= {0.2, 0.4, 0.6, 0.8, 1.0}
        # the whole KS family carries the inversion
        assert hasattr(LinearKS(None, None), "confidence_set")

    def test_ks_test_permutation_route(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        params = (2.0, 0.5, 0.1)
        kw = {"N": 100, "M": 100}
        D_ana, p_ana = regressor_pt.ks_test(params, x_obs, y_obs, **kw)
        D_perm, p_perm = regressor_pt.ks_test(params, x_obs, y_obs, permutations=20, **kw)
        assert D_perm == D_ana
        assert np.isclose(p_perm * 21, round(p_perm * 21), atol=1e-9)
        assert p_perm >= 1 / 21
        assert (D_perm, p_perm) == regressor_pt.ks_test(params, x_obs, y_obs, permutations=20, **kw)
        # the default stays the analytic approximation, off that grid
        assert not np.isclose(p_ana * 21, round(p_ana * 21), atol=1e-9)

    def test_jax_backend(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        regressor_ks = LogLinearKS(regressor_pt.xflow, regressor_pt.yflow, seed=0, backend="jax")
        kw = {"alpha": 0.05, "N": 200, "permutations": 50}
        cs = regressor_ks.confidence_set(x_obs, y_obs, self.PARAMS_LIST, **kw)
        assert cs.params.shape == (125, 3)
        assert np.array_equal(cs.member, cs.p > 0.05)
        assert not cs.empty
        assert np.all(cs.stat >= 0)
        assert np.allclose(cs.p * 51, np.round(cs.p * 51), atol=1e-9)
        assert cs.p.min() >= 1 / 51
        again = regressor_ks.confidence_set(x_obs, y_obs, self.PARAMS_LIST, **kw)
        np.testing.assert_array_equal(cs.p, again.p)
        np.testing.assert_array_equal(cs.stat, again.stat)
        # both backends invert the same test on their own synthetic samples:
        # the members agree except near the boundary
        cs_np = LogLinearKS(regressor_pt.xflow, regressor_pt.yflow, seed=0).confidence_set(
            x_obs, y_obs, self.PARAMS_LIST, **kw, num_process=2
        )
        assert np.mean(cs.member == cs_np.member) >= 0.85
        # fit's zoom-in runs on the same backend, weighted by the analytic p
        params_mean, params_std, res_arr = regressor_ks.fit(
            x_obs,
            y_obs,
            params_list=[
                np.linspace(1.0, 3.0, 4),
                np.linspace(-0.5, 1.5, 4),
                np.linspace(0.05, 0.2, 3),
            ],
            N=200,
            max_i=1,
            refine=False,
        )
        assert res_arr.shape == (1000, 5)  # the one regenerated 10^3 grid of max_i=1
        assert np.all((res_arr[:, 4] >= 0) & (res_arr[:, 4] <= 1))
        assert params_mean.shape == params_std.shape == (3,)
        with pytest.raises(ValueError, match="func_x2y_jax"):
            RegressorKS(
                None,
                None,
                loglinear_scatter,
                parser=parser_anylinear,
                print_mean_std=print_mean_std_loglinear,
                backend="jax",
            )
        with pytest.raises(ValueError, match="backend"):
            LogLinearKS(None, None, backend="torch")


@pytest.mark.slow
class TestEarlyStop:
    """The early stop of the grid fit's zoom-in."""

    PARAMS_LIST = [np.linspace(1.5, 2.5, 4), np.linspace(0.2, 0.8, 4), np.linspace(0.05, 0.2, 3)]

    def test_early_stop_knobs(self, fitted_regressors, capsys):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        reg = LogLinearEnergyPT(
            regressor_pt.xflow, regressor_pt.yflow, permutations=20, backend="jax", seed=0
        )
        kw = {"params_list": self.PARAMS_LIST, "N": 100, "refine": False, "verbose": True}
        reg.fit(x_obs, y_obs, max_i=2, early_stop=False, **kw)
        assert "max iteration reached" in capsys.readouterr().out
        # a patience the loop cannot reach never settles
        reg.fit(x_obs, y_obs, max_i=2, stop_patience=5, **kw)
        assert "max iteration reached" in capsys.readouterr().out
        # the default either settles or reaches max_i; both end with a grid
        mean, _, res = reg.fit(x_obs, y_obs, max_i=6, **kw)
        out = capsys.readouterr().out
        assert ("settled" in out) or ("max iteration reached" in out)
        assert res.shape[1] == 5
        assert np.all(np.isfinite(mean))


@pytest.mark.slow
class TestGridFitQuasiRandomPoints:
    """``fit(n_points=...)``: every search of the zoom-in and the refinement
    evaluates a scrambled Sobol point set of the round's box in place of a
    grid."""

    AXES = [np.linspace(1.5, 2.5, 4), np.linspace(0.2, 0.8, 4), np.linspace(0.05, 0.2, 3)]

    def test_the_first_round_is_the_same_point_set_on_both_backends(self, fitted_regressors):
        regressor_pt, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors
        kw = {"params_list": self.AXES, "N": 100, "max_i": 0, "refine": False, "n_points": 64}
        res_np = regressor_pt.fit(x_obs, y_obs, num_process=2, **kw)[2]
        res_jax = regressor_pt_jax.fit(x_obs, y_obs, **kw)[2]
        assert res_np.shape == res_jax.shape == (64, 5)
        # the regressors share their seed, which fixes the scramble: both
        # backends score the same points, inside the initial box
        np.testing.assert_allclose(res_np[:, :3], res_jax[:, :3])
        low = [axis[0] for axis in self.AXES]
        high = [axis[-1] for axis in self.AXES]
        assert (res_np[:, :3] >= low).all()
        assert (res_np[:, :3] <= high).all()
        assert np.corrcoef(res_np[:, 3], res_jax[:, 3])[0, 1] > 0.9

    def test_reproducible_under_the_regressor_seed(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors

        def fit(seed):
            regressor = LogLinearEnergyPT(
                regressor_pt.xflow, regressor_pt.yflow, permutations=20, seed=seed
            )
            return regressor.fit(
                x_obs,
                y_obs,
                params_list=self.AXES,
                N=100,
                num_process=1,
                max_i=1,
                refine=False,
                n_points=64,
            )[2]

        np.testing.assert_array_equal(fit(5), fit(5))
        assert not np.allclose(fit(5)[:, :3], fit(6)[:, :3])

    def test_the_refinement_searches_the_refine_box(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        regressor = LogLinearEnergyPT(
            regressor_pt.xflow, regressor_pt.yflow, permutations=20, backend="jax", seed=0
        )
        boxes = []
        gen_new_grid = regressor.gen_new_grid

        def recording_gen_new_grid(res_arr, **kwargs):
            axes = gen_new_grid(res_arr, **kwargs)
            boxes.append([(axis[0], axis[-1]) for axis in axes])
            return axes

        regressor.gen_new_grid = recording_gen_new_grid
        res = regressor.fit(
            x_obs,
            y_obs,
            params_list=self.AXES,
            N=100,
            max_i=2,
            n_points=64,
            gen_new_grid_kwargs={"n": 3},
        )[2]
        # two zoom rounds, then the refinement; every search has n_points
        # points whatever n the grid generator was given
        assert len(boxes) == 3
        assert res.shape == (64, 5)
        low = [lo for lo, _ in boxes[-1]]
        high = [hi for _, hi in boxes[-1]]
        assert (res[:, :3] >= low).all()
        assert (res[:, :3] <= high).all()

    def test_the_zoom_closes_on_the_truth(self, fitted_regressors):
        _, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors
        mean, std, res = regressor_pt_jax.fit(
            x_obs, y_obs, params_list=self.AXES, N=300, max_i=10, refine=False, n_points=256
        )
        assert res.shape == (256, 5)
        assert np.all(np.isfinite(mean))
        assert np.all(std > 0)
        truth = [TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]]
        assert np.all(np.abs(mean - truth) < [0.1, 0.06, 0.05])

    def test_n_points_below_one_raises(self, fitted_regressors):
        _, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors
        with pytest.raises(ValueError, match="n_points must be at least 1"):
            regressor_pt_jax.fit(x_obs, y_obs, params_list=self.AXES, N=50, n_points=0)
