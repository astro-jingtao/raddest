import jax.numpy as jnp
import numpy as np
import pytest

from raddest.api.fitter import (
    LinearKS,
    LogLinearEnergyGrad,
    LogLinearEnergyPT,
    LogLinearKS,
    RegressorEnergyGrad,
    RegressorEnergyPT,
    RegressorGrid,
)
from raddest.api.flowvi import FlowVI
from raddest.reg import energy
from raddest.reg.constructor import construct_generator_cond, construct_ks_compare
from raddest.transfer import NegLogPlus

TRUE_PARAMS = {"k": 2.0, "b": 0.5, "sig": 0.1}


def make_obs_data(n=400, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 3, size=n)
    x_err = rng.uniform(0.05, 0.15, size=n)
    x_obs = rng.normal(x, x_err)

    y = 10 ** (
        TRUE_PARAMS["k"] * np.log10(x)
        + TRUE_PARAMS["b"]
        + rng.normal(scale=TRUE_PARAMS["sig"], size=n)
    )
    y_err = 0.05 * y
    y_obs = rng.normal(y, y_err)

    return x_obs, x_err, y_obs, y_err


def fit_tiny_flow(x_obs, x_err):
    flow_vi = FlowVI(
        x_min=float(x_obs.min()) * 0.5,
        x_max=float(x_obs.max()) * 1.1,
        x_err_min=0,
        x_err_max=float(x_err.max()) * 1.2,
        transfer=NegLogPlus(),
        transfer_params=[float(np.median(x_obs)), float(np.median(x_err))],
    )
    flow_vi.fit(
        x_obs,
        x_err,
        n_pre=20,
        n_train=50,
        n_node=7,
        verbose=False,
        x_min=float(x_obs.min()) * 0.5,
        x_max=float(x_obs.max()) * 1.1,
        x_err_min=0,
        x_err_max=float(x_err.max()) * 1.2,
        early_stop=False,
    )
    return flow_vi


@pytest.fixture(scope="module")
def fitted_regressors():
    np.random.seed(0)
    x_obs, x_err, y_obs, y_err = make_obs_data()

    xflow = fit_tiny_flow(x_obs, x_err)
    yflow = fit_tiny_flow(y_obs, y_err)

    regressor_pt = LogLinearEnergyPT(xflow, yflow, permutations=50)
    regressor_pt_jax = LogLinearEnergyPT(xflow, yflow, permutations=50, backend="jax")
    regressor_grad = LogLinearEnergyGrad(xflow, yflow)
    return regressor_pt, regressor_pt_jax, regressor_grad, x_obs, x_err, y_obs, y_err


@pytest.mark.slow
class TestLogLinearEnergyPT:
    def test_fit_recovers_params(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors

        params_list = [
            np.linspace(1.0, 3.0, 4),
            np.linspace(-0.5, 1.5, 4),
            np.linspace(0.05, 0.2, 3),
        ]

        params_mean, params_std, res_arr = regressor_pt.fit(
            x_obs, y_obs, params_list=params_list, N=300, num_process=2, max_i=1, refine=False
        )

        assert res_arr.shape[1] == 5
        assert np.all(params_std >= 0)
        assert abs(params_mean[0] - TRUE_PARAMS["k"]) < 0.6
        assert abs(params_mean[1] - TRUE_PARAMS["b"]) < 0.6
        assert abs(params_mean[2] - TRUE_PARAMS["sig"]) < 0.15

    def test_energy_test_prefers_true_params(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        np.random.seed(1)

        _, p_good, overfit_good = regressor_pt.energy_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=300,
            M=300,
            permutations=100,
        )
        _, p_bad, overfit_bad = regressor_pt.energy_test(
            (4.0, 2.0, 0.4), x_obs, y_obs, N=300, M=300, permutations=100
        )

        assert p_good > p_bad
        assert isinstance(overfit_good, bool)
        assert isinstance(overfit_bad, bool)
        assert overfit_bad is False

    def test_energy_test_scale_forwarded(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        params = (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"])
        kw = {"N": 200, "M": 200, "permutations": 50, "seed": 2}
        E, p, _ = regressor_pt.energy_test(params, x_obs, y_obs, **kw)
        E_unit, p_unit, _ = regressor_pt.energy_test(params, x_obs, y_obs, scale=[1.0, 1.0], **kw)
        assert E_unit == pytest.approx(E)
        assert p_unit == p
        E_scaled, p_scaled, _ = regressor_pt.energy_test(
            params, x_obs, y_obs, scale=[1.0, 4.0], **kw
        )
        assert E_scaled != pytest.approx(E, rel=1e-3)
        assert 0 < p_scaled <= 1

    def test_grad_fit_reproducible_under_seed(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors
        kw = {"N": 200, "n_step": 300, "check_per_step": 100}

        p_a, h_a = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], seed=0, **kw)
        p_b, h_b = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], seed=0, **kw)
        p_c, _ = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], seed=1, **kw)
        np.testing.assert_array_equal(p_a, p_b)
        np.testing.assert_array_equal(h_a, h_b)
        assert not np.allclose(p_a, p_c)

        p_d, h_d = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], seed=0, n_seeds=2, **kw)
        assert p_d.shape == (3,)
        assert len(h_d) == len(h_a)
        with pytest.raises(ValueError, match="n_seeds"):
            regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], seed=0, n_seeds=0, **kw)

    def test_energy_test_weights_stay_one_tailed(self, fitted_regressors, monkeypatch):
        # the grid compare calls energy_test without the two-tailed option
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        calls = []
        real_energy_test = energy.energy_test

        def spy(x, y, **kwargs):
            calls.append(kwargs)
            return real_energy_test(x, y, **kwargs)

        monkeypatch.setattr(energy, "energy_test", spy)
        np.random.seed(3)
        stat, p = regressor_pt.compare_constructor(
            regressor_pt.generator_cond,
            np.linspace(1, 3, 50),
            np.linspace(1, 3, 50),
            np.linspace(5, 40, 100),
            np.full(100, 0.5),
            x_obs=x_obs,
            y_obs=y_obs,
        )(TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"])
        assert len(calls) == 1
        assert "two_tailed" not in calls[0]
        assert isinstance(stat, float)
        assert isinstance(p, float)


@pytest.mark.slow
class TestLogLinearEnergyPTJaxBackend:
    def test_fit_recovers_params(self, fitted_regressors):
        _, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors

        params_list = [
            np.linspace(1.0, 3.0, 4),
            np.linspace(-0.5, 1.5, 4),
            np.linspace(0.05, 0.2, 3),
        ]

        params_mean, params_std, res_arr = regressor_pt_jax.fit(
            x_obs, y_obs, params_list=params_list, N=300, num_process=1, max_i=1, refine=False
        )

        assert res_arr.shape[1] == 5
        assert np.all(params_std >= 0)
        assert abs(params_mean[0] - TRUE_PARAMS["k"]) < 0.6
        assert abs(params_mean[1] - TRUE_PARAMS["b"]) < 0.6
        assert abs(params_mean[2] - TRUE_PARAMS["sig"]) < 0.15

    def test_invalid_backend_and_chunk_combination(self, fitted_regressors):
        regressor_pt, *_ = fitted_regressors
        xflow, yflow = regressor_pt.xflow, regressor_pt.yflow
        with pytest.raises(ValueError, match="must be 'numpy' or 'jax'"):
            LogLinearEnergyPT(xflow, yflow, backend="gpu")
        with pytest.raises(ValueError, match="numpy backend"):
            LogLinearEnergyPT(xflow, yflow, chunk_size=50, chunk_iter=5, backend="jax")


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
class TestLogLinearEnergyGrad:
    def test_fit_decreases_loss_and_moves_toward_truth(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors

        params_0 = jnp.asarray([1.5, 0.0, 0.2], dtype=jnp.float32)
        params_hat, loss_history = regressor_grad.fit(
            x_obs, y_obs, params_0, N=300, lr=5e-2, n_step=2000, check_per_step=100, seed=0
        )

        assert loss_history[-1] < loss_history[0]

        d0 = np.linalg.norm(
            np.asarray(params_0) - [TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]]
        )
        d1 = np.linalg.norm(params_hat - [TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]])
        assert d1 < d0


class TestRegressorEnergyGradValidation:
    def test_missing_jax_func_raises(self):
        with pytest.raises(TypeError):
            RegressorEnergyGrad(None, None, func_x2y=lambda x, p: x)


@pytest.mark.slow
class TestBackendFitParity:
    """The numpy and jax grid backends produce the same fit on shared inputs.

    Both fits run on the same flows, observed data, and synthetic-side inputs
    (``fit(seed=...)`` fixes the x draw and the y error-matching table for
    both), and clip the synthetic y to the same configured y range; the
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
            seed=0,
        )
        mean_jax, std_jax, res_jax = regressor_pt_jax.fit(
            x_obs,
            y_obs,
            params_list=params_list,
            N=300,
            num_process=1,
            max_i=1,
            refine=False,
            seed=0,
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

    def test_fit_seed_makes_the_numpy_grid_reproducible(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        params_list = [
            np.linspace(1.8, 2.2, 2),
            np.linspace(0.3, 0.7, 2),
            np.linspace(0.05, 0.15, 2),
        ]

        def fit(seed, global_seed):
            np.random.seed(global_seed)
            return regressor_pt.fit(
                x_obs,
                y_obs,
                params_list=params_list,
                N=300,
                num_process=1,
                max_i=1,
                refine=False,
                seed=seed,
            )[2]

        # every column — parameters, statistics, and permutation p-values —
        # is identical for the same seed whatever numpy's global RNG holds
        np.testing.assert_array_equal(fit(5, 3), fit(5, 99))
        assert not np.allclose(fit(5, 3)[:, 3], fit(6, 3)[:, 3])

    def test_fit_seed_reaches_the_ks_compare(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        regressor_ks = LogLinearKS(regressor_pt.xflow, regressor_pt.yflow)
        params_list = [
            np.linspace(1.8, 2.2, 2),
            np.linspace(0.3, 0.7, 2),
            np.linspace(0.05, 0.15, 2),
        ]

        def fit(seed):
            return regressor_ks.fit(
                x_obs,
                y_obs,
                params_list=params_list,
                N=300,
                num_process=1,
                max_i=0,
                refine=False,
                seed=seed,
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
            return lambda *params: (1.0, 1.0)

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
