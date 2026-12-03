import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from raddest.api.fitter import (
    LinearKS,
    LinearML,
    LogLinearEnergyGrad,
    LogLinearKS,
    LogLinearML,
    LogLinearStudentTML,
    PiecewiseLogLinearML,
    PiecewiseLogLinearStudentTML,
    RegressorBase,
    RegressorEnergyPT,
    RegressorGrid,
    RegressorKS,
    SaturatedLogLinearML,
)
from raddest.reg.constructor import construct_ks_compare
from raddest.tools import data_hash

TRUE_PARAMS = {"k": 2.0, "b": 0.5, "sig": 0.1}


@pytest.fixture(scope="module")
def ml_regressor(session_flows):
    xflow, yflow = session_flows
    return LogLinearML(xflow, yflow)


@pytest.mark.slow
class TestLogLinearMLFit:
    def test_fit_recovers_params(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data

        params_ml, params_std, cov = ml_regressor.fit(
            x_obs, x_err, y_obs, y_err, params_0=jnp.asarray([1.5, 0.0, 0.2]), n_step=3000
        )

        assert params_ml.shape == (3,)
        assert params_std.shape == (3,)
        assert cov.shape == (3, 3)
        assert abs(float(params_ml[0]) - TRUE_PARAMS["k"]) < 0.5
        assert np.all(np.asarray(params_std) >= 0)

    def test_log_likelihood_and_posterior(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data

        ll = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.5, 0.1]))
        assert ll.shape == (1,)
        assert jnp.all(jnp.isfinite(ll))

        lp = ml_regressor.log_posterior(x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.5, 0.1]))
        assert lp.shape == (1,)

        # invalid scatter is excluded by the prior
        lp_bad = ml_regressor.log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.5, -0.1])
        )
        assert float(lp_bad[0]) == -jnp.inf

    def test_get_cov(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        cov = ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, params=jnp.asarray([2.0, 0.5, 0.1]))
        assert cov.shape == (3, 3)

    def test_get_ext_data_int_methods(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        for int_method in ["ghq", "qmc", "inter_grid"]:
            x_ext, y_ext, w = ml_regressor.get_ext_data(
                x_obs, x_err, y_obs, y_err, n=5, int_method=int_method
            )
            assert x_ext.shape == y_ext.shape == w.shape

    def test_sample_and_tests(self, ml_regressor, obs_data):
        x_obs, _, y_obs, _ = obs_data
        np.random.seed(2)

        out = ml_regressor.sample((TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]), N=300)
        assert len(out) == 6
        assert all(np.asarray(o).shape == (300,) for o in out)

        _D, p = ml_regressor.ks_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=300,
            M=100,
            K=1,
        )
        assert 0 <= p <= 1

        D_lst, p_lst = ml_regressor.ks_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=300,
            M=100,
            K=2,
        )
        assert len(D_lst) == len(p_lst) == 2

        # default M (= number of observed points)
        _D, _p = ml_regressor.ks_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]), x_obs, y_obs, N=200
        )
        _E, _p, _overfit = ml_regressor.energy_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=200,
            permutations=50,
        )

        E, p, overfit = ml_regressor.energy_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=200,
            M=100,
            K=1,
            permutations=50,
        )
        assert E >= 0
        assert 0 < p <= 1
        assert isinstance(overfit, bool)

        E_lst, p_lst, overfit_lst = ml_regressor.energy_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=200,
            M=100,
            K=2,
            permutations=50,
        )
        assert len(E_lst) == len(p_lst) == len(overfit_lst) == 2

        _E1, p1 = ml_regressor.energy_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=200,
            M=100,
            permutations=50,
            two_tailed=False,
        )
        assert 0 < p1 <= 1

    def test_seed_makes_sample_and_tests_reproducible(self, ml_regressor, obs_data):
        x_obs, _, y_obs, _ = obs_data
        params = (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"])

        a = ml_regressor.sample(params, N=100, seed=1)
        b = ml_regressor.sample(params, N=100, seed=1)
        c = ml_regressor.sample(params, N=100, seed=2)
        for u, v in zip(a, b):
            np.testing.assert_array_equal(u, v)
        assert not np.array_equal(np.asarray(a[0]), np.asarray(c[0]))

        assert ml_regressor.ks_test(params, x_obs, y_obs, N=150, M=100, K=2, seed=5) == (
            ml_regressor.ks_test(params, x_obs, y_obs, N=150, M=100, K=2, seed=5)
        )
        assert ml_regressor.energy_test(
            params, x_obs, y_obs, N=150, M=100, K=2, permutations=50, seed=5
        ) == ml_regressor.energy_test(
            params, x_obs, y_obs, N=150, M=100, K=2, permutations=50, seed=5
        )

    def test_ks_test_m_too_large_warns(self, ml_regressor, obs_data, capsys):
        x_obs, _, y_obs, _ = obs_data
        np.random.seed(3)
        _D, _p = ml_regressor.ks_test((2.0, 0.5, 0.1), x_obs, y_obs, N=200, M=10**6)
        assert "Warning" in capsys.readouterr().out

    def test_get_posterior_qmc(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        params_grid, weight = ml_regressor.get_posterior_qmc(
            x_obs, x_err, y_obs, y_err, l_bounds=[1.5, 0.0, 0.05], u_bounds=[2.5, 1.0, 0.2], m=4
        )
        assert params_grid.shape == (16, 3)
        assert weight.shape == (16,)
        assert bool(jnp.all(weight >= 0))

    def test_get_posterior_mcmc(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        nwalkers = 6
        initial_state = jnp.asarray(
            np.random.default_rng(0).normal([2.0, 0.5, 0.1], 0.05, size=(nwalkers, 3))
        )
        sampler = ml_regressor.get_posterior_mcmc(
            x_obs, x_err, y_obs, y_err, ndim=3, initial_state=initial_state, nsteps=20
        )
        assert sampler.chain.shape == (nwalkers, 20, 3)


@pytest.mark.slow
class TestOtherMLRegressors:
    def test_linear_ml_moves_and_stays_finite(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        regressor = LinearML(xflow, yflow)
        params_ml, _std, _cov = regressor.fit(
            x_obs, x_err, y_obs, y_err, params_0=jnp.asarray([1.5, 0.5, 0.2]), n_step=3000
        )
        assert jnp.all(jnp.isfinite(params_ml))
        assert float(jnp.max(jnp.abs(params_ml - jnp.asarray([1.5, 0.5, 0.2])))) > 0

    def test_saturated_log_linear_ml(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        regressor = SaturatedLogLinearML(xflow, yflow, width=0.1)
        params_ml, _std, _cov = regressor.fit(
            x_obs,
            x_err,
            y_obs,
            y_err,
            params_0=jnp.asarray([2.0, 0.0, -0.5, 0.5, -2.0, 2.0, 0.2]),
            n_step=1500,
        )
        assert jnp.all(jnp.isfinite(params_ml))

    def test_piecewise_log_linear_ml(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        regressor = PiecewiseLogLinearML(xflow, yflow, n_piece=2, width=0.05)
        params_ml, _std, _cov = regressor.fit(
            x_obs,
            x_err,
            y_obs,
            y_err,
            params_0=jnp.asarray([0.5, 0.0, 2.0, 2.0, 0.5, 0.2]),
            n_step=1500,
        )
        assert jnp.all(jnp.isfinite(params_ml))
        assert float(params_ml[-1]) > 0  # scatter stays positive

        k_lst, _b_lst, _x_lst, _sig = regressor.to_each_piece_params(np.asarray(params_ml))
        assert len(k_lst) == 2

    def test_piecewise_log_linear_ml_with_constraint(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        A_eq = jnp.asarray([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]])
        b_eq = jnp.asarray([4.0])
        regressor = PiecewiseLogLinearML(xflow, yflow, n_piece=2, width=0.05, A_eq=A_eq, b_eq=b_eq)
        params_ml, _std, _cov = regressor.fit(
            x_obs,
            x_err,
            y_obs,
            y_err,
            params_0=jnp.asarray([0.5, 0.0, 2.0, 2.0, 0.5, 0.2]),
            n_step=200,
        )
        np.testing.assert_allclose(
            np.asarray(params_ml)[2] + np.asarray(params_ml)[3], 4.0, rtol=1e-4
        )

    def test_loglinear_student_t_ml(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        regressor = LogLinearStudentTML(xflow, yflow)
        params_ml, _std, _cov = regressor.fit(
            x_obs, x_err, y_obs, y_err, params_0=jnp.asarray([1.5, 0.0, 10.0, 0.2]), n_step=1500
        )
        assert jnp.all(jnp.isfinite(params_ml))

    def test_piecewise_student_t_ml_is_broken(self, session_flows):
        # The class references a step factory that does not exist (see
        # TODO.md); instantiating it raises NameError as shipped.
        xflow, yflow = session_flows
        with pytest.raises(NameError):
            PiecewiseLogLinearStudentTML(xflow, yflow, n_piece=2)


@pytest.mark.slow
class TestLogLinearKSFit:
    def test_fit_with_refine(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, _, y_obs, _ = obs_data
        regressor = LogLinearKS(xflow, yflow)

        params_mean, _params_std, res_arr = regressor.fit(
            x_obs,
            y_obs,
            params_list=[
                np.linspace(1.5, 2.5, 3),
                np.linspace(0.0, 1.0, 3),
                np.linspace(0.05, 0.15, 2),
            ],
            N=200,
            num_process=2,
            max_i=1,
            verbose=True,
            gen_new_grid_kwargs={"n": 3},
            gen_new_grid_refine_kwargs={"n": 3},
        )

        assert res_arr.shape[1] == 5
        assert abs(params_mean[0] - TRUE_PARAMS["k"]) < 0.8

    def test_unknown_gen_new_grid_rejected(self, session_flows):
        xflow, yflow = session_flows
        with pytest.raises(ValueError, match="Unknown gen_new_grid"):
            RegressorGrid(
                xflow,
                yflow,
                lambda x, p: x,
                parser=lambda r, i: r,
                print_mean_std=lambda a, b: None,
                gen_new_grid="bogus",
            )


class TestRegressorBaseBranches:
    def test_no_generator_cond_raises(self, session_flows):
        xflow, yflow = session_flows
        base = RegressorBase(xflow, yflow)
        with pytest.raises(ValueError, match="No conditional generator"):
            base.sample((1.0, 0.0, 0.1), N=10)

    def test_energy_test_m_too_large_warns(self, ml_regressor, obs_data, capsys):
        x_obs, _, y_obs, _ = obs_data
        np.random.seed(4)
        _E, _p, _overfit = ml_regressor.energy_test(
            (2.0, 0.5, 0.1), x_obs, y_obs, N=100, M=10**6, permutations=10
        )
        assert "Warning" in capsys.readouterr().out

    def test_qmc_bounds_length_mismatch(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        with pytest.raises(ValueError, match="same length"):
            ml_regressor.get_posterior_qmc(
                x_obs, x_err, y_obs, y_err, l_bounds=[1.5, 2.5], u_bounds=[0.0, 1.0, 2.0]
            )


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


class TestScatterAndPriorBodies:
    def test_sample_calls_scatters(self, session_flows, obs_data):
        xflow, yflow = session_flows
        _x_obs, _, _y_obs, _ = obs_data
        np.random.seed(5)
        out = SaturatedLogLinearML(xflow, yflow, width=0.1).sample(
            (2.0, 0.0, -0.5, 0.5, -2.0, 2.0, 0.1), N=50
        )
        assert np.asarray(out[1]).shape == (50,)

        np.random.seed(6)
        out = PiecewiseLogLinearML(xflow, yflow, n_piece=2).sample(
            (0.5, 0.0, 2.0, 2.0, 0.5, 0.1), N=50
        )
        assert np.asarray(out[1]).shape == (50,)

        np.random.seed(7)
        out = LogLinearStudentTML(xflow, yflow).sample((2.0, 0.5, 10.0, 0.1), N=50)
        assert np.asarray(out[1]).shape == (50,)

        np.random.seed(8)
        out = LinearML(xflow, yflow).sample((2.0, 1.0, 0.1), N=50)
        assert np.asarray(out[1]).shape == (50,)

    def test_log_priors_evaluate(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data

        lp = SaturatedLogLinearML(xflow, yflow, width=0.1).log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.0, -0.5, 0.5, -2.0, 2.0, 0.1])
        )
        assert jnp.all(jnp.isfinite(lp))

        lp = PiecewiseLogLinearML(xflow, yflow, n_piece=2).log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([0.5, 0.0, 2.0, 2.0, 0.5, 0.1])
        )
        assert jnp.all(jnp.isfinite(lp))

        lp = LogLinearStudentTML(xflow, yflow).log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.5, 10.0, 0.1])
        )
        assert jnp.all(jnp.isfinite(lp))

        lp = LinearML(xflow, yflow).log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 1.0, 0.1])
        )
        assert jnp.all(jnp.isfinite(lp))

        # SaturatedLogLinearML prior flags a bad configuration (x0 > x1)
        lp_bad = SaturatedLogLinearML(xflow, yflow, width=0.1).log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.0, 0.5, -0.5, -2.0, 2.0, 0.1])
        )
        assert float(lp_bad[0]) == -jnp.inf


@pytest.mark.slow
class TestLinearKS:
    def test_init_and_ranges(self, session_flows, obs_data):
        xflow, yflow = session_flows
        regressor = LinearKS(xflow, yflow)
        kwargs = regressor._set_gen_new_grid_kwargs(None)
        assert len(kwargs["range_par"]) == 3
        refine_kwargs = regressor._set_gen_new_grid_refine_kwargs(None)
        assert len(refine_kwargs["range_par"]) == 3
        assert refine_kwargs["n"] == 20


@pytest.mark.slow
class TestEnergyGradVerbose:
    def test_verbose_and_converged(self, session_flows, obs_data, capsys):
        xflow, yflow = session_flows
        x_obs, _, y_obs, _ = obs_data
        regressor = LogLinearEnergyGrad(xflow, yflow)

        # lr = 0 keeps params fixed, so the convergence check fires
        params_hat, loss_history = regressor.fit(
            x_obs,
            y_obs,
            jnp.asarray([1.5, 0.0, 0.2]),
            N=100,
            lr=0.0,
            n_step=1000,
            check_per_step=100,
            verbose=True,
        )
        assert "converged" in capsys.readouterr().out
        assert params_hat.shape == (3,)
        assert len(loss_history) >= 2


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

    def test_energy_regressor_is_grid_not_ks(self):
        assert issubclass(RegressorEnergyPT, RegressorGrid)
        assert not issubclass(RegressorEnergyPT, RegressorKS)


@pytest.mark.slow
class TestMLSeeds:
    def test_design_and_fit_reproducible_under_seed(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        params = jnp.asarray([2.0, 0.5, 0.1])
        # the integration design rests on a KDE sample drawn from the
        # regressor's seed by default: two default calls are identical, the
        # same per-call seed gives the same likelihood, another differs
        ll_a = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, params, seed=1)
        ll_b = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, params, seed=1)
        assert float(ll_a[0]) == float(ll_b[0])
        ll_default = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, params)
        ll_default_again = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, params)
        assert float(ll_default[0]) == float(ll_default_again[0])
        assert float(ll_default[0]) != float(ll_a[0])
        ll_c = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, params, seed=2)
        assert float(ll_c[0]) != float(ll_a[0])
        # two regressors built without a seed drew different ones
        other = LogLinearML(ml_regressor.xflow, ml_regressor.yflow)
        assert isinstance(other.seed, int)
        assert other.seed != ml_regressor.seed
        assert float(other.log_likelihood(x_obs, x_err, y_obs, y_err, params)[0]) != float(
            ll_default[0]
        )
        # a seeded regressor's default design is the per-call seed's
        seeded = LogLinearML(ml_regressor.xflow, ml_regressor.yflow, seed=1)
        assert float(seeded.log_likelihood(x_obs, x_err, y_obs, y_err, params)[0]) == float(ll_a[0])

        fit_a = ml_regressor.fit(x_obs, x_err, y_obs, y_err, params_0=params, n_step=200, seed=1)
        fit_b = ml_regressor.fit(x_obs, x_err, y_obs, y_err, params_0=params, n_step=200, seed=1)
        for arr_a, arr_b in zip(fit_a, fit_b):
            np.testing.assert_array_equal(np.asarray(arr_a), np.asarray(arr_b))
        # the covariance comes from the design the trainer ran on
        cov_design = ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], n=21, seed=1)
        np.testing.assert_allclose(np.asarray(fit_a[2]), np.asarray(cov_design), rtol=1e-6)

    def test_fit_record_and_get_cov_check(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        params = jnp.asarray([2.0, 0.5, 0.1])
        fit_a = ml_regressor.fit(
            x_obs, x_err, y_obs, y_err, params_0=params, n_step=200, n=15, seed=1
        )
        rec = ml_regressor.fit_record_
        np.testing.assert_allclose(rec.params, np.asarray(fit_a[0]))
        assert rec.design["n"] == 15
        assert rec.design["seed"] == 1
        assert rec.data_hash == data_hash(x_obs, x_err, y_obs, y_err)
        # the fit's design at the estimate: no warning; last_fit reproduces it
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cov_design = ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], n=15, seed=1)
            cov_whole = ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, last_fit=True)
        np.testing.assert_allclose(np.asarray(fit_a[2]), np.asarray(cov_design), rtol=1e-6)
        np.testing.assert_array_equal(np.asarray(cov_whole), np.asarray(cov_design))
        with pytest.raises(ValueError, match="leave these arguments"):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], last_fit=True)
        with pytest.raises(ValueError, match="leave these arguments"):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, last_fit=True, n=15)
        # another n, another point, other data, another seed: each is reported
        with pytest.warns(UserWarning, match=r"n=21 \(fit: 15\)"):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], seed=1)
        with pytest.warns(UserWarning, match="params="):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, params, n=15, seed=1)
        with pytest.warns(UserWarning, match="the data differ"):
            ml_regressor.get_cov(x_obs, x_err, y_obs + 1e-6, y_err, fit_a[0], n=15, seed=1)
        with pytest.warns(UserWarning, match="seed="):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], n=15, seed=2)
        with pytest.raises(ValueError, match="last fit's design"):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], seed=1, check="raise")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, params, check="skip")
        with pytest.raises(ValueError, match="check must be"):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, params, check="ignore")

    def test_posterior_tools_reproducible_under_seed(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        kw = {"l_bounds": [1.5, 0.0, 0.05], "u_bounds": [2.5, 1.0, 0.2], "m": 3}
        grid_a, w_a = ml_regressor.get_posterior_qmc(x_obs, x_err, y_obs, y_err, seed=1, **kw)
        grid_b, w_b = ml_regressor.get_posterior_qmc(x_obs, x_err, y_obs, y_err, seed=1, **kw)
        np.testing.assert_array_equal(grid_a, grid_b)
        np.testing.assert_array_equal(np.asarray(w_a), np.asarray(w_b))
        grid_c, _ = ml_regressor.get_posterior_qmc(x_obs, x_err, y_obs, y_err, seed=2, **kw)
        assert not np.array_equal(grid_a, grid_c)

        nwalkers = 6
        initial_state = jnp.asarray(
            np.random.default_rng(0).normal([2.0, 0.5, 0.1], 0.05, size=(nwalkers, 3))
        )
        kw = {"ndim": 3, "initial_state": initial_state, "nsteps": 20}
        chain_a = ml_regressor.get_posterior_mcmc(x_obs, x_err, y_obs, y_err, seed=1, **kw)
        chain_b = ml_regressor.get_posterior_mcmc(x_obs, x_err, y_obs, y_err, seed=1, **kw)
        np.testing.assert_array_equal(chain_a.chain, chain_b.chain)
        chain_c = ml_regressor.get_posterior_mcmc(x_obs, x_err, y_obs, y_err, seed=2, **kw)
        assert not np.array_equal(chain_a.chain, chain_c.chain)
