import os
import warnings

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from raddest.api.fitter import (
    LinearKS,
    LogLinearEnergyGrad,
    LogLinearEnergyPT,
    LogLinearKS,
    RegressorEnergyGrad,
    RegressorEnergyPT,
    RegressorGrid,
    RegressorKS,
)
from raddest.api.flowvi import FlowVI
from raddest.grid_search import parser_anylinear, print_mean_std_loglinear
from raddest.reg import energy
from raddest.reg.constructor import construct_generator_cond, construct_ks_compare
from raddest.reg.mock import loglinear_scatter
from raddest.tools import data_hash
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


def fit_session_flow(x_obs, x_err):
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
        seed=0,
    )
    return flow_vi


@pytest.fixture(scope="module")
def fitted_regressors():
    np.random.seed(0)
    x_obs, x_err, y_obs, y_err = make_obs_data()

    xflow = fit_session_flow(x_obs, x_err)
    yflow = fit_session_flow(y_obs, y_err)

    regressor_pt = LogLinearEnergyPT(xflow, yflow, permutations=50, seed=0, weight="permutation")
    regressor_pt_jax = LogLinearEnergyPT(
        xflow, yflow, permutations=50, backend="jax", seed=0, weight="permutation"
    )
    regressor_grad = LogLinearEnergyGrad(xflow, yflow, seed=0)
    return regressor_pt, regressor_pt_jax, regressor_grad, x_obs, x_err, y_obs, y_err


def _grad_parts(fitted_regressors):
    """(grad regressor, x_obs, y_obs, xflow, yflow) of the module fixture."""
    regressor_grad, x_obs, y_obs = fitted_regressors[2], fitted_regressors[3], fitted_regressors[5]
    return regressor_grad, x_obs, y_obs, regressor_grad.xflow, regressor_grad.yflow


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
            x_obs,
            y_obs,
            params_list=params_list,
            N=300,
            num_process=2,
            max_i=1,
            refine=False,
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
        E_uv, p_uv, _ = regressor_pt.energy_test(params, x_obs, y_obs, scale="unit_variance", **kw)
        assert E_uv != pytest.approx(E, rel=1e-3)
        assert 0 < p_uv <= 1

    def test_grad_fit_reproducible_under_the_constructor_seed(self, fitted_regressors):
        regressor_grad, x_obs, y_obs, xflow, yflow = _grad_parts(fitted_regressors)
        kw = {"N": 200, "n_step": 300, "check_per_step": 100}

        p_a, h_a = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        p_b, h_b = LogLinearEnergyGrad(xflow, yflow, seed=0).fit(
            x_obs, y_obs, [1.5, 0.0, 0.2], **kw
        )
        p_c, _ = LogLinearEnergyGrad(xflow, yflow, seed=1).fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        np.testing.assert_array_equal(p_a, p_b)
        np.testing.assert_array_equal(h_a, h_b)
        assert not np.allclose(p_a, p_c)

        p_d, h_d = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], n_seeds=2, **kw)
        assert p_d.shape == (3,)
        assert len(h_d) == len(h_a)
        with pytest.raises(ValueError, match="n_seeds"):
            regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], n_seeds=0, **kw)
        # the seed is a constructor argument only
        with pytest.raises(TypeError, match="seed"):
            regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], seed=0, **kw)
        with pytest.raises(TypeError, match="seed"):
            regressor_grad.covariance(x_obs, y_obs, p_a, N=200, seed=0)
        with pytest.raises(TypeError, match="seed"):
            regressor_grad.bootstrap(x_obs, y_obs, p_a, B=2, N=100, n_step=100, seed=0)

    def test_unseeded_regressor_draws_one_seed_at_construction(self, fitted_regressors):
        _, _, _, x_obs, _, y_obs, _ = fitted_regressors
        xflow, yflow = _grad_parts(fitted_regressors)[3:]
        kw = {"N": 200, "n_step": 300, "check_per_step": 100}
        # no seed given: one is drawn at construction and recorded, so the
        # regressor repeats its fit and a second unseeded regressor differs
        regressor = LogLinearEnergyGrad(xflow, yflow)
        assert isinstance(regressor.seed, int)
        p_a, _ = regressor.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        p_b, _ = regressor.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        np.testing.assert_array_equal(p_a, p_b)
        other = LogLinearEnergyGrad(xflow, yflow)
        assert other.seed != regressor.seed
        p_c, _ = other.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        assert not np.allclose(p_a, p_c)
        # the recorded seed reproduces the fit and its sandwich on a seeded
        # regressor; another seed gives another design
        seeded = LogLinearEnergyGrad(xflow, yflow, seed=regressor.seed)
        p_a2, _ = seeded.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        np.testing.assert_array_equal(p_a2, p_a)
        sw_default = regressor.covariance(x_obs, y_obs, p_a, N=200)
        np.testing.assert_array_equal(
            sw_default.cov, seeded.covariance(x_obs, y_obs, p_a, N=200).cov
        )
        assert not np.allclose(other.covariance(x_obs, y_obs, p_a, N=200).cov, sw_default.cov)
        # a Generator is consumed for one int seed; the recorded seed
        # reproduces that fit
        from_gen = LogLinearEnergyGrad(xflow, yflow, seed=np.random.default_rng(5))
        assert isinstance(from_gen.seed, int)
        p_g, _ = from_gen.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        p_g2, _ = LogLinearEnergyGrad(xflow, yflow, seed=from_gen.seed).fit(
            x_obs, y_obs, [1.5, 0.0, 0.2], **kw
        )
        np.testing.assert_array_equal(p_g2, p_g)
        # the fit takes no seed: the constructor's is the only entrance
        with pytest.raises(TypeError, match="seed"):
            regressor.fit(x_obs, y_obs, [1.5, 0.0, 0.2], seed=1, **kw)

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
            x_obs,
            y_obs,
            params_list=params_list,
            N=300,
            num_process=1,
            max_i=1,
            refine=False,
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

    def test_fit_starts_no_worker_process(self, fitted_regressors, monkeypatch):
        # the whole grid runs in this process: nothing may fork
        _, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors

        def no_fork():
            raise AssertionError("the jax grid backend forked a worker process")

        # raising=False: os.fork does not exist on Windows, where nothing forks
        monkeypatch.setattr(os, "fork", no_fork, raising=False)
        params_mean, _, res_arr = regressor_pt_jax.fit(
            x_obs,
            y_obs,
            params_list=[[1.5, 2.5], [0.0, 1.0], [0.05, 0.2]],
            N=200,
            max_i=1,
            refine=False,
        )
        assert res_arr.shape[1] == 5
        assert res_arr.shape[0] > 0
        assert np.all(np.isfinite(params_mean))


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
class TestRegressorSeed:
    """The regressor's seed is drawn at construction and is the default of
    its tools' per-call ``seed``."""

    def test_unseeded_regressors_draw_a_seed_at_construction(self, fitted_regressors):
        regressor_pt, *_ = fitted_regressors
        for cls in (LogLinearEnergyPT, LogLinearEnergyGrad, LogLinearKS):
            a = cls(regressor_pt.xflow, regressor_pt.yflow)
            b = cls(regressor_pt.xflow, regressor_pt.yflow)
            assert isinstance(a.seed, int)
            assert a.seed != b.seed
        assert isinstance(LogLinearEnergyPT(None, None, seed=np.random.default_rng(3)).seed, int)

    def test_sample_and_tests_default_to_the_regressor_seed(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        params = (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"])
        a = regressor_pt.sample(params, N=50)
        np.testing.assert_array_equal(a[0], regressor_pt.sample(params, N=50)[0])
        assert not np.array_equal(a[0], regressor_pt.sample(params, N=50, seed=1)[0])
        other = LogLinearEnergyPT(regressor_pt.xflow, regressor_pt.yflow, permutations=20)
        assert not np.array_equal(other.sample(params, N=50)[0], a[0])
        # the tests: the statistic (a continuous quantity) repeats under the
        # default and moves under another seed
        kw = {"N": 100, "M": 100, "permutations": 20}
        E_a, p_a, _ = regressor_pt.energy_test(params, x_obs, y_obs, **kw)
        E_b, p_b, _ = regressor_pt.energy_test(params, x_obs, y_obs, **kw)
        assert E_a == E_b
        assert p_a == p_b
        E_c, _, _ = regressor_pt.energy_test(params, x_obs, y_obs, seed=1, **kw)
        assert E_c != E_a
        D_a, _ = regressor_pt.ks_test(params, x_obs, y_obs, N=100, M=100)
        D_b, _ = regressor_pt.ks_test(params, x_obs, y_obs, N=100, M=100)
        assert D_a == D_b
        D_c, _ = regressor_pt.ks_test(params, x_obs, y_obs, N=100, M=100, seed=1)
        assert D_c != D_a


@pytest.mark.slow
class TestLogLinearEnergyGrad:
    def test_fit_decreases_loss_and_moves_toward_truth(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors

        params_0 = jnp.asarray([1.5, 0.0, 0.2], dtype=jnp.float32)
        params_hat, loss_history = regressor_grad.fit(
            x_obs, y_obs, params_0, N=300, lr=5e-2, n_step=2000, check_per_step=100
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


class TestEnergyGradCovariance:
    def test_reproducible_parts_and_n_seeds(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors
        kw = {"N": 150, "n_step": 200, "check_per_step": 100}
        theta, _ = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        sw = regressor_grad.covariance(x_obs, y_obs, theta, N=150)
        assert sw.cov.shape == (3, 3)
        np.testing.assert_allclose(sw.cov, sw.data + sw.simulation, rtol=1e-6)
        assert np.all(np.linalg.eigvalsh(sw.cov) >= -1e-12)
        assert np.all(np.diag(sw.data) > 0)
        assert np.all(np.diag(sw.simulation) > 0)
        np.testing.assert_allclose(sw.std, np.sqrt(np.diag(sw.cov)))
        again = regressor_grad.covariance(x_obs, y_obs, theta, N=150)
        np.testing.assert_allclose(again.cov, sw.cov, rtol=1e-5)
        with pytest.raises(ValueError, match="n_seeds"):
            regressor_grad.covariance(x_obs, y_obs, theta, n_seeds=0)
        # two averaged designs run through the same assembly: the first design
        # is the n_seeds=1 one (child 0 of the seed), the second is new, and the
        # simulation part is the sum of both designs' score covariances over
        # 4 N (one design of 2 N points)
        sw2 = regressor_grad.covariance(x_obs, y_obs, theta, N=150, n_seeds=2)
        np.testing.assert_allclose(sw2.cov, sw2.data + sw2.simulation, rtol=1e-6)
        losses = regressor_grad._build_losses(
            x_obs,
            y_obs,
            N=150,
            seed=0,
            n_seeds=2,
            scale=None,
            x_range=None,
            x_err_range=None,
            y_range=None,
            y_err_range=None,
        )
        p32 = jnp.asarray(theta, dtype=jnp.float32)
        sim_pieces = [loss.scores(p32)[1] for loss in losses]
        h_inv = np.linalg.inv(np.mean([loss.hessian(p32) for loss in losses], axis=0))
        expected_sim = (
            h_inv @ (sum(np.cov(b, rowvar=False, ddof=1) / len(b) for b in sim_pieces) / 4) @ h_inv
        )
        np.testing.assert_allclose(sw2.simulation, expected_sim, rtol=1e-5)

    def test_at_n_seeds_rescales_the_simulation_part(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors
        kw = {"N": 150, "n_step": 200, "check_per_step": 100}
        theta, _ = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        sw = regressor_grad.covariance(x_obs, y_obs, theta, N=150)
        assert sw.n_seeds == 1
        # the data part stays, the simulation part divides by the number of designs
        for n_seeds in (1, 2, 5):
            at = sw.at_n_seeds(n_seeds)
            assert at.n_seeds == n_seeds
            np.testing.assert_array_equal(at.data, sw.data)
            np.testing.assert_allclose(at.simulation, sw.simulation / n_seeds, rtol=1e-7)
            np.testing.assert_allclose(at.cov, at.data + at.simulation, rtol=1e-6)
            np.testing.assert_allclose(
                at.std, np.sqrt(np.diag(sw.data) + np.diag(sw.simulation) / n_seeds), rtol=1e-6
            )
        np.testing.assert_array_equal(sw.at_n_seeds(1).cov, sw.cov)
        # the count is the base: from a sandwich evaluated on two designs the
        # method scales relative to those two, and K = 2 returns the sandwich
        sw2 = regressor_grad.covariance(x_obs, y_obs, theta, N=150, n_seeds=2, check="skip")
        assert sw2.n_seeds == 2
        np.testing.assert_allclose(sw2.at_n_seeds(2).cov, sw2.cov, rtol=1e-12)
        np.testing.assert_allclose(sw2.at_n_seeds(4).simulation, sw2.simulation / 2, rtol=1e-12)
        # the closed form's agreement with the exact K-design evaluation is a
        # measurement of the design noise (within 10% at N = 2000, 31% at this
        # mock's N = 150, platform-dependent in sigma), not a test fixture
        with pytest.raises(ValueError, match="n_seeds"):
            sw.at_n_seeds(0)


class TestEnergyGradScale:
    KW = {"N": 150, "n_step": 300, "check_per_step": 100}
    P0 = [1.5, 0.0, 0.2]

    def test_unit_scale_is_the_identity_and_a_common_factor_changes_nothing(
        self, fitted_regressors
    ):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, history = reg.fit(x_obs, y_obs, self.P0, **self.KW)
        assert reg.fit_record_.design["scale"] is None
        theta_ones, history_ones = reg.fit(x_obs, y_obs, self.P0, scale=[1, 1], **self.KW)
        np.testing.assert_array_equal(theta_ones, theta)
        np.testing.assert_array_equal(history_ones, history)
        np.testing.assert_array_equal(reg.fit_record_.design["scale"], [1.0, 1.0])

        theta_c, history_c = reg.fit(x_obs, y_obs, self.P0, scale=[2.5, 2.5], **self.KW)
        np.testing.assert_allclose(theta_c, theta, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(history_c[0], 2.5 * history[0], rtol=1e-5)
        # the sandwich is invariant too; the two fits end at estimates that
        # differ by float32 rounding of the optimization path, and the
        # sandwich's small entries are sensitive to a 1e-6 shift of the point
        cov = reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 1])
        cov_c = reg.covariance(x_obs, y_obs, theta_c, N=150, scale=[2.5, 2.5])
        np.testing.assert_allclose(cov_c.std, cov.std, rtol=0.03)

    def test_covariance_and_bootstrap_take_the_scale_explicitly(self, fitted_regressors):
        # the fit's scale is recorded but not reused: the default is no
        # scaling, so the estimator's own sandwich asks for its scale
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = reg.fit(x_obs, y_obs, self.P0, scale=[1, 3], **self.KW)
        np.testing.assert_array_equal(reg.fit_record_.design["scale"], [1.0, 3.0])
        cov_default = reg.covariance(x_obs, y_obs, theta, N=150)
        cov_unscaled = reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 1])
        cov_scaled = reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 3])
        np.testing.assert_allclose(cov_default.cov, cov_unscaled.cov, rtol=1e-5)
        assert not np.allclose(cov_scaled.cov, cov_default.cov, rtol=1e-3)
        # passing the recorded scale back, or asking for the fit's whole
        # design, gives the fitted estimator's sandwich
        np.testing.assert_array_equal(
            reg.covariance(x_obs, y_obs, theta, N=150, scale=reg.fit_record_.design["scale"]).cov,
            cov_scaled.cov,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            np.testing.assert_array_equal(
                reg.covariance(x_obs, y_obs, last_fit=True).cov, cov_scaled.cov
            )

        # the refits here use other settings than the fit on purpose, so the
        # design check is skipped
        boot_kw = {"B": 2, "N": 100, "n_step": 100, "check_per_step": 100, "check": "skip"}
        boot_default = reg.bootstrap(x_obs, y_obs, theta, **boot_kw)
        boot_unscaled = reg.bootstrap(x_obs, y_obs, theta, scale=[1, 1], **boot_kw)
        boot_scaled = reg.bootstrap(x_obs, y_obs, theta, scale=[1, 3], **boot_kw)
        np.testing.assert_array_equal(boot_default.params, boot_unscaled.params)
        assert not np.array_equal(boot_scaled.params, boot_default.params)

    def test_preset_refused_on_the_loss(self, fitted_regressors):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        with pytest.raises(TypeError, match="unit_variance"):
            reg.fit(x_obs, y_obs, self.P0, scale="unit_variance", N=100, n_step=100)


class TestEnergyGradFitRecord:
    """``fit`` records what it did; ``covariance`` and ``bootstrap`` check
    their arguments against it, or take it wholesale with ``last_fit=True``."""

    KW = {"N": 150, "n_step": 200, "check_per_step": 100, "scale": [1, 3]}

    def test_fit_records_data_params_and_design(self, fitted_regressors):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = reg.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **self.KW)
        rec = reg.fit_record_
        np.testing.assert_array_equal(rec.params, theta)
        assert rec.data_hash == data_hash(x_obs, y_obs)
        assert rec.data_hash != data_hash(x_obs, y_obs + 1e-9)
        assert rec.design["N"] == 150
        assert rec.design["n_seeds"] == 1
        np.testing.assert_array_equal(rec.design["scale"], [1.0, 3.0])
        assert rec.design["x_range"] == (reg.xflow.x_min, reg.xflow.x_max)
        assert rec.optimizer is None
        assert rec.optimizer_kwargs["n_step"] == 200

    def test_last_fit_takes_the_whole_design(self, fitted_regressors):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = reg.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **self.KW)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            explicit = reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 3])
            whole = reg.covariance(x_obs, y_obs, last_fit=True)
            again = reg.covariance(x_obs, y_obs, last_fit=True)
        np.testing.assert_array_equal(whole.cov, explicit.cov)
        np.testing.assert_array_equal(again.cov, explicit.cov)
        with pytest.raises(ValueError, match="leave these arguments"):
            reg.covariance(x_obs, y_obs, last_fit=True, N=150)
        with pytest.raises(ValueError, match="leave these arguments"):
            reg.covariance(x_obs, y_obs, theta, last_fit=True)
        fresh = LogLinearEnergyGrad(reg.xflow, reg.yflow)
        with pytest.raises(ValueError, match="previous fit"):
            fresh.covariance(x_obs, y_obs, last_fit=True)
        # the bootstrap refits with the fit's design, scale and optimizer settings
        boot_kw = {"B": 2}
        whole_boot = reg.bootstrap(x_obs, y_obs, last_fit=True, **boot_kw)
        explicit_boot = reg.bootstrap(
            x_obs, y_obs, theta, N=150, n_step=200, scale=[1, 3], **boot_kw
        )
        np.testing.assert_array_equal(whole_boot.params, explicit_boot.params)
        with pytest.raises(ValueError, match="leave these arguments"):
            reg.bootstrap(x_obs, y_obs, last_fit=True, lr=1e-3, **boot_kw)

    def test_mismatches_are_reported(self, fitted_regressors):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = reg.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **self.KW)
        # the fit's design at the estimate: no warning (params to rounding)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 3])
            reg.covariance(x_obs, y_obs, theta + 1e-9, N=150, scale=[1, 3])
        with pytest.warns(UserWarning, match=r"N=1000 \(fit: 150\)"):
            reg.covariance(x_obs, y_obs, theta, scale=[1, 3])
        with pytest.warns(UserWarning, match="scale=None \\(fit: "):
            reg.covariance(x_obs, y_obs, theta, N=150)
        with pytest.warns(UserWarning, match="params="):
            reg.covariance(x_obs, y_obs, [2.5, 0.0, 0.2], N=150, scale=[1, 3])
        with pytest.warns(UserWarning, match="the data differ"):
            reg.covariance(x_obs, y_obs + 1e-6, theta, N=150, scale=[1, 3])
        with pytest.warns(UserWarning, match="x_range="):
            reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 3], x_range=(1.0, 2.0))
        # several differences are listed in one warning
        with pytest.warns(UserWarning, match="last fit's design") as record:
            reg.covariance(x_obs, y_obs, theta)
        assert len(record) == 1
        assert "N=1000" in str(record[0].message)
        assert "scale=None" in str(record[0].message)
        with pytest.raises(ValueError, match="last fit's design"):
            reg.covariance(x_obs, y_obs, theta, check="raise")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reg.covariance(x_obs, y_obs, theta, check="skip")
        with pytest.raises(ValueError, match="check must be"):
            reg.covariance(x_obs, y_obs, theta, check="ignore")
        with pytest.raises(ValueError, match="needs params"):
            reg.covariance(x_obs, y_obs)
        # before any fit there is nothing to compare against
        fresh = LogLinearEnergyGrad(reg.xflow, reg.yflow)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fresh.covariance(x_obs, y_obs, theta, N=50)

    def test_bootstrap_checks_the_optimizer_settings(self, fitted_regressors):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = reg.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **self.KW)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reg.bootstrap(x_obs, y_obs, theta, B=2, N=150, n_step=200, scale=[1, 3])
        with pytest.warns(UserWarning, match=r"n_step=10000 \(fit: 200\)"):
            reg.bootstrap(x_obs, y_obs, theta, B=2, N=150, scale=[1, 3])
        with pytest.warns(UserWarning, match="optimizer="):
            reg.bootstrap(
                x_obs,
                y_obs,
                theta,
                B=2,
                N=150,
                n_step=200,
                scale=[1, 3],
                optimizer=optax.adam(1e-2),
            )
        with pytest.raises(ValueError, match="last fit's design"):
            reg.bootstrap(x_obs, y_obs, theta, B=2, N=150, scale=[1, 3], check="raise")


class TestEnergyGradBootstrap:
    def test_pairs_and_parametric(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], N=100, n_step=300)
        kw = {"B": 3, "N": 100, "n_step": 500, "check": "skip"}
        res = regressor_grad.bootstrap(x_obs, y_obs, theta, **kw)
        assert res.params.shape == (3, 3)
        assert res.std.shape == (3,)
        assert np.all(res.std > 0)
        assert np.all(res.ci_lower < theta)
        assert np.all(res.ci_upper > theta)
        # a pairs resample keeps about 63% of the points distinct
        assert np.all((res.n_unique > 0.5 * len(x_obs)) & (res.n_unique < len(x_obs)))
        assert res.method == "pairs"
        # the replicates follow the regressor's seed: the same regressor
        # (or one built with the same seed) repeats them, another seed differs
        again = regressor_grad.bootstrap(x_obs, y_obs, theta, **kw)
        np.testing.assert_array_equal(res.params, again.params)
        same = LogLinearEnergyGrad(regressor_grad.xflow, regressor_grad.yflow, seed=0)
        np.testing.assert_array_equal(same.bootstrap(x_obs, y_obs, theta, **kw).params, res.params)
        other = LogLinearEnergyGrad(regressor_grad.xflow, regressor_grad.yflow, seed=7)
        assert not np.array_equal(other.bootstrap(x_obs, y_obs, theta, **kw).params, res.params)
        # an unseeded regressor drew its seed at construction: it repeats its
        # replicates, and another unseeded regressor differs
        unseeded = LogLinearEnergyGrad(regressor_grad.xflow, regressor_grad.yflow)
        first = unseeded.bootstrap(x_obs, y_obs, theta, **kw)
        second = unseeded.bootstrap(x_obs, y_obs, theta, **kw)
        np.testing.assert_array_equal(first.params, second.params)
        another = LogLinearEnergyGrad(regressor_grad.xflow, regressor_grad.yflow)
        assert not np.array_equal(another.bootstrap(x_obs, y_obs, theta, **kw).params, first.params)
        res_par = regressor_grad.bootstrap(x_obs, y_obs, theta, method="parametric", **kw)
        assert res_par.method == "parametric"
        assert np.all(res_par.n_unique == len(x_obs))
        assert not np.array_equal(res_par.params, res.params)
        with pytest.raises(ValueError, match="method"):
            regressor_grad.bootstrap(x_obs, y_obs, theta, method="wild", **kw)
        with pytest.raises(ValueError, match="B must"):
            regressor_grad.bootstrap(x_obs, y_obs, theta, **{**kw, "B": 1})
        with pytest.raises(ValueError, match="alpha"):
            regressor_grad.bootstrap(x_obs, y_obs, theta, alpha=1.0, **kw)

    def test_pairs_mean_is_the_design_averaged_estimate(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors
        kw = {"B": 4, "N": 100, "n_step": 300, "check": "skip"}
        theta, _ = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], N=100, n_step=300)
        res = regressor_grad.bootstrap(x_obs, y_obs, theta, **kw)
        # the replicate mean, and its standard error: the sandwich's data part
        # and the replicate std over sqrt(B) in quadrature
        sandwich = regressor_grad.covariance(x_obs, y_obs, theta, N=100, check="skip")
        np.testing.assert_allclose(res.mean, res.params.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(
            res.mean_std, np.sqrt(np.diag(sandwich.data) + res.std**2 / 4), rtol=1e-6
        )
        # the data part alone is the B -> infinity limit
        assert np.all(res.mean_std > np.sqrt(np.diag(sandwich.data)))
        # last_fit=True is the same bootstrap, mean included
        from_record = regressor_grad.bootstrap(x_obs, y_obs, last_fit=True, B=4)
        np.testing.assert_array_equal(from_record.params, res.params)
        np.testing.assert_allclose(from_record.mean_std, res.mean_std, rtol=1e-12)
        # at n_seeds=K the replicates are K-design refits and the data part is
        # the K-design sandwich's
        res2 = regressor_grad.bootstrap(x_obs, y_obs, theta, n_seeds=2, **kw)
        sandwich2 = regressor_grad.covariance(x_obs, y_obs, theta, N=100, n_seeds=2, check="skip")
        np.testing.assert_allclose(res2.mean, res2.params.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(
            res2.mean_std, np.sqrt(np.diag(sandwich2.data) + res2.std**2 / 4), rtol=1e-6
        )
        # the parametric replicates are centred on the estimate: no design average
        res_par = regressor_grad.bootstrap(x_obs, y_obs, theta, method="parametric", **kw)
        assert res_par.mean is None
        assert res_par.mean_std is None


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
class TestGridQmcAndEarlyStop:
    """The qmc noise knob of the grid regressors and the early stop of fit."""

    PARAMS_LIST = [np.linspace(1.5, 2.5, 4), np.linspace(0.2, 0.8, 4), np.linspace(0.05, 0.2, 3)]

    def test_qmc_fit_on_both_backends_is_reproducible(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        xflow, yflow = regressor_pt.xflow, regressor_pt.yflow
        for make in (
            lambda: LogLinearKS(xflow, yflow, backend="jax", qmc=True, seed=0),
            lambda: LogLinearKS(xflow, yflow, qmc=True, seed=0),
            lambda: LogLinearEnergyPT(
                xflow, yflow, permutations=20, backend="jax", qmc=True, seed=0
            ),
        ):
            reg = make()
            assert reg.qmc is True
            kw = {"params_list": self.PARAMS_LIST, "N": 100, "max_i": 1, "refine": False}
            if reg.backend == "numpy":
                kw["num_process"] = 2
            a = reg.fit(x_obs, y_obs, **kw)
            b = reg.fit(x_obs, y_obs, **kw)
            # one zoom round: the regenerated grid has 10 points per axis
            assert a[2].shape == (10**3, 5)
            np.testing.assert_array_equal(a[2], b[2])
            assert np.all(np.isfinite(a[2]))
        # the same regressor without qmc draws different noise
        kw = {"params_list": self.PARAMS_LIST, "N": 100, "max_i": 1, "refine": False}
        mc = LogLinearKS(xflow, yflow, backend="jax", seed=0).fit(x_obs, y_obs, **kw)[2]
        qmc = LogLinearKS(xflow, yflow, backend="jax", qmc=True, seed=0).fit(x_obs, y_obs, **kw)[2]
        assert not np.array_equal(mc[:, 3], qmc[:, 3])

    def test_qmc_needs_a_scatter_with_eps(self):
        with pytest.raises(ValueError, match="eps"):
            RegressorKS(
                None,
                None,
                lambda x, p: x,
                parser=lambda res, iargs: res,
                print_mean_std=lambda m, s: None,
                qmc=True,
            )
        # the library scatter functions qualify
        assert LinearKS(None, None, qmc=True).qmc is True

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
